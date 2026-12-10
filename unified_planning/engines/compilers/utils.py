# Copyright 2021-2023 AIPlan4EU project
# Copyright 2024-2026 Unified Planning library and its maintainers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""This module defines different utility functions for the compilers."""

import bidict
import itertools
from ortools.sat.python import cp_model

import warnings
from fractions import Fraction
import unified_planning as up
from unified_planning.exceptions import (
    UPConflictingEffectsException,
    UPUsageError,
    UPProblemDefinitionError,
)
from unified_planning.exceptions import (
    UPConflictingEffectsException,
    UPProblemDefinitionError,
    UPUsageError,
)
from unified_planning.environment import Environment
from unified_planning.model.contingent import SensingAction
from unified_planning.model import (
    FNode,
    TimeInterval,
    Action,
    InstantaneousAction,
    DurativeAction,
    Problem,
    Effect,
    Expression,
    Fluent,
    BoolExpression,
    NumericConstant,
    SimulatedEffect,
    Parameter,
    Variable,
    DurationInterval,
    TimePointInterval,
    PlanQualityMetric,
    MinimizeActionCosts,
    MinimizeExpressionOnFinalState,
    MaximizeExpressionOnFinalState,
    Oversubscription,
    TemporalOversubscription,
    AbstractProblem,
    OperatorKind,
)
from unified_planning.plans import ActionInstance
from unified_planning.model.types import _IntType
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    OrderedDict,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)


def check_and_simplify_conditions(
    problem: AbstractProblem, action: DurativeAction, simplifier
) -> Tuple[bool, List[Tuple[TimeInterval, FNode]]]:
    """
    Simplifies conditions and if it is False (a contraddiction)
    returns False, otherwise returns True. A contradiction on an interval that might be empty
    (see :func:`~unified_planning.model.timing.is_never_empty`) does not make the action
    infeasible: it is kept as a `False` condition, satisfied only by the durations that make
    that interval empty.
    If the simplification is True (a tautology) removes all conditions at the given timing.
    If the simplification is still an AND rewrites back every "arg" of the AND
    in the conditions.
    If the simplification is not an AND sets the simplification as the only
    condition at the given timing.
    Then, the new conditions are returned as a List[Tuple[Timing, FNode]] and the user can
    decide how to use the new conditions.
    """
    # new action conditions
    nac: List[Tuple[TimeInterval, FNode]] = []
    # i = interval, lc = list condition
    for i, lc in action.conditions.items():
        # conditions (as an And FNode)
        c = problem.environment.expression_manager.And(lc)
        # conditions simplified
        cs = simplifier.simplify(c)
        if cs.is_bool_constant():
            if not cs.bool_constant_value():
                if up.model.timing.is_never_empty(i, action.duration):
                    return (
                        False,
                        [],
                    )
                nac.append((i, cs))
        else:
            if cs.is_and():
                for new_cond in cs.args:
                    nac.append((i, new_cond))
            else:
                nac.append((i, cs))
    return (True, nac)


def check_and_simplify_preconditions(
    problem: AbstractProblem, action: InstantaneousAction, simplifier
) -> Tuple[bool, List[FNode]]:
    """
    Simplifies preconditions and if it is False (a contraddiction)
    returns False, otherwise returns True.
    If the simplification is True (a tautology) removes all preconditions.
    If the simplification is still an AND rewrites back every "arg" of the AND
    in the preconditions
    If the simplification is not an AND sets the simplification as the only
    precondition.
    Then, the new preconditions are returned as a List[FNode] and the user can
    decide how to use the new preconditions.
    """
    # action preconditions
    ap = action.preconditions
    if len(ap) == 0:
        return (True, [])
    # preconditions (as an And FNode)
    p = problem.environment.expression_manager.And(ap)
    # preconditions simplified
    ps = simplifier.simplify(p)
    # new action preconditions
    nap: List[FNode] = []
    if ps.is_bool_constant():
        if not ps.bool_constant_value():
            return (False, [])
    else:
        if ps.is_and():
            nap.extend(ps.args)
        else:
            nap.append(ps)
    action._set_preconditions(nap)
    return (True, nap)


def _naming_list(subs: Dict[Expression, Expression]) -> List[str]:
    """Builds the fresh-name suffix for a grounded action from its substitution map. Kept as
    a separate call (instead of at the very top of `create_action_with_given_subs`) so it, and
    the `FNode.__repr__` call `str(value)` triggers, are only paid for an accepted candidate,
    not for one rejected by the early feasibility check below."""
    naming_list = []
    for param, value in subs.items():
        assert isinstance(param, Parameter)
        assert isinstance(value, FNode)
        naming_list.append(str(value))
    return naming_list


def _substitute_and_simplify_preconditions(
    preconditions: List[FNode],
    subs: Dict[Expression, Expression],
    simplifier,
    em,
) -> Optional[List[FNode]]:
    """Substitutes `subs` into `preconditions` and simplifies their conjunction, returning
    the resulting precondition list, or `None` if the conjunction simplifies to a
    contradiction (the grounding is infeasible).

    Used by `create_action_with_given_subs` to test feasibility *before* cloning the action,
    building its name or rebuilding its effects -- all of which are wasted work for a
    candidate that gets rejected here anyway -- and, on the accepted path, to compute the
    action's final preconditions directly instead of substituting them once (raw) and then
    simplifying them a second time via `check_and_simplify_preconditions`.
    """
    if not preconditions:
        return []
    substituted = [p.substitute(subs) for p in preconditions]
    ps = simplifier.simplify(em.And(substituted))
    if ps.is_bool_constant():
        return [] if ps.bool_constant_value() else None
    if ps.is_and():
        return list(ps.args)
    return [ps]


def create_effect_with_given_subs(
    problem: Problem,
    old_effect: Effect,
    simplifier,
    subs: Dict[Expression, Expression],
) -> Optional[Effect]:
    em = problem.environment.expression_manager
    new_fluent = old_effect.fluent.substitute(subs)
    if new_fluent.is_fluent_exp():
        new_fluent = em.FluentExp(
            new_fluent.fluent(),
            tuple(simplifier.simplify(a) for a in new_fluent.args),
        )
    new_value = simplifier.simplify(old_effect.value.substitute(subs))
    new_condition = simplifier.simplify(old_effect.condition.substitute(subs))
    if new_condition == em.FALSE():
        return None
    else:
        return Effect(
            new_fluent, new_value, new_condition, old_effect.kind, old_effect.forall
        )


def create_action_with_given_subs(
    problem: Problem,
    old_action: Action,
    simplifier,
    subs: Dict[Expression, Expression],
) -> Optional[Action]:
    """
    This method is used to instantiate the actions parameters to a constant.

    ``old_action`` is cloned first (preserving its exact subclass and any subclass-only
    data, e.g. a :class:`~unified_planning.model.contingent.SensingAction`'s
    ``observed_fluents``), then its preconditions/conditions, effects, and (for a `DurativeAction`)
    duration and continuous effects are rebuilt on the clone through the given substitution.

    When ``subs`` is empty (``old_action`` has no parameters), the action keeps its
    original name instead of going through :func:`get_fresh_name`: since ``old_action``
    is still registered in ``problem`` under that name, `get_fresh_name` would otherwise
    treat it as colliding with itself and rename it needlessly.

    For an `InstantaneousAction`, feasibility is checked *before* any of the above: its
    preconditions are substituted and simplified first, and if that simplifies to a
    contradiction, `None` is returned immediately without cloning the action, computing its
    name, or rebuilding its effects -- all of which would otherwise be wasted work for a
    candidate that gets rejected anyway. (This does not extend to `DurativeAction` yet: its
    conditions are de-duplicated per timing interval by `add_condition` on the way in, so an
    early check over the raw substituted list is not guaranteed to see the same argument
    multiset as the current post-clone path when substitution collapses two distinct lifted
    conditions into one.)
    """
    em = problem.environment.expression_manager
    c_subs = cast(Dict[Parameter, FNode], subs)
    if isinstance(old_action, InstantaneousAction):
        new_preconditions = _substitute_and_simplify_preconditions(
            old_action.preconditions, subs, simplifier, em
        )
        if new_preconditions is None:
            return None
        naming_list = _naming_list(subs)
        new_action: InstantaneousAction
        if type(old_action) is InstantaneousAction:
            # Cloned without effects: they would only be immediately discarded and rebuilt
            # below from old_action's (not new_action's) effects, so cloning them first via
            # the generic clone() would be pure waste -- see _clone_without_effects's docstring.
            new_action = old_action._clone_without_effects()
        else:
            # Any InstantaneousAction *subclass* (SensingAction, InstantaneousMotionAction,
            # or any future one) falls back to a full clone() + clear_effects() instead.
            new_action = cast(InstantaneousAction, old_action.clone())
            new_action.clear_effects()
        new_action.name = (
            old_action.name
            if not subs
            else get_fresh_name(problem, old_action.name, naming_list)
        )
        new_action._parameters = OrderedDict()
        if isinstance(new_action, SensingAction):
            # observed_fluents is SensingAction-only, so create_effect_with_given_subs
            # (which only knows about preconditions/effects) can't substitute it; do it here.
            new_action._observed_fluents = [
                f.substitute(subs) for f in new_action.observed_fluents
            ]
        new_action._set_preconditions(new_preconditions)

        old_effects = old_action.effects
        old_simulated_effect = old_action.simulated_effect
        for e in old_effects:
            new_effect = create_effect_with_given_subs(problem, e, simplifier, subs)
            if new_effect is not None:
                # We try to add the new effect, but a compiler might generate conflicting effects,
                # so the action is just considered invalid
                try:
                    new_action._add_effect_instance(new_effect)
                except UPConflictingEffectsException:
                    return None
        if old_simulated_effect is not None:
            new_fluents = []
            for f in old_simulated_effect.fluents:
                new_fluents.append(f.substitute(subs))

            def fun(_problem, _state, _):
                assert old_simulated_effect is not None
                return old_simulated_effect.function(_problem, _state, c_subs)

            # this rebuilds a simulated effect the user already defined (and got
            # warned about), so the deprecation warning is silenced here
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                new_simulated_effect = SimulatedEffect(new_fluents, fun)
            # We try to add the new simulated effect, but a compiler might generate conflicting effects,
            # so the action is just considered invalid
            try:
                new_action.set_simulated_effect(new_simulated_effect)
            except UPConflictingEffectsException:
                return None
        return new_action
    elif isinstance(old_action, DurativeAction):
        naming_list = _naming_list(subs)
        new_durative_action = cast(DurativeAction, old_action.clone())
        new_durative_action.name = (
            old_action.name
            if not subs
            else get_fresh_name(problem, old_action.name, naming_list)
        )
        new_durative_action._parameters = OrderedDict()
        old_duration = new_durative_action.duration
        new_duration = DurationInterval(
            simplifier.simplify(old_duration.lower.substitute(subs)),
            simplifier.simplify(old_duration.upper.substitute(subs)),
            old_duration.is_left_open(),
            old_duration.is_right_open(),
        )
        try:
            new_durative_action.set_duration_constraint(new_duration)
        except UPProblemDefinitionError:
            # the simplified interval is empty or admits no positive duration, so this
            # grounding can never be applied
            return None

        old_conditions = {
            i: list(cl) for i, cl in new_durative_action.conditions.items()
        }
        new_durative_action.clear_conditions()
        for i, cl in old_conditions.items():
            for c in cl:
                new_durative_action.add_condition(i, c.substitute(subs))

        old_effects_by_timing = {
            t: list(el) for t, el in new_durative_action.effects.items()
        }
        old_simulated_effects = dict(new_durative_action.simulated_effects)
        old_continuous_effects = {
            i: list(el) for i, el in new_durative_action.continuous_effects.items()
        }
        new_durative_action.clear_effects()
        new_durative_action.clear_continuous_effects()
        for t, effects_list in old_effects_by_timing.items():
            for e in effects_list:
                new_effect = create_effect_with_given_subs(problem, e, simplifier, subs)
                if new_effect is not None:
                    # We try to add the new effect, but a compiler might generate conflicting effects,
                    # so the action is just considered invalid
                    try:
                        new_durative_action._add_effect_instance(t, new_effect)
                    except UPConflictingEffectsException:
                        return None
        for i, ce_list in old_continuous_effects.items():
            for ce in ce_list:
                new_continuous_effect = create_effect_with_given_subs(
                    problem, ce, simplifier, subs
                )
                if new_continuous_effect is not None:
                    new_durative_action._add_continuous_effect_instance(
                        i, new_continuous_effect
                    )
        for t, old_se in old_simulated_effects.items():
            new_fluents = []
            for f in old_se.fluents:
                new_fluents.append(f.substitute(subs))

            # _inner_simulated_effect bound as a default: the closure outlives the
            # iteration, so capturing the loop variable would make every timing call
            # the last one's function.
            def durative_fun(_problem, _state, _, _inner_simulated_effect=old_se):
                return _inner_simulated_effect.function(_problem, _state, c_subs)

            # this rebuilds a simulated effect the user already defined (and got
            # warned about), so the deprecation warning is silenced here
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                new_simulated_effect = SimulatedEffect(new_fluents, durative_fun)
            # We try to add the new simulated effect, but a compiler might generate conflicting effects,
            # so the action is just considered invalid
            try:
                new_durative_action.set_simulated_effect(t, new_simulated_effect)
            except UPConflictingEffectsException:
                return None
        is_feasible, new_conditions = check_and_simplify_conditions(
            problem, new_durative_action, simplifier
        )
        if not is_feasible:
            return None
        new_durative_action.clear_conditions()
        for interval, c in new_conditions:
            new_durative_action.add_condition(interval, c)
        return new_durative_action
    else:
        raise NotImplementedError


def get_fresh_name(
    problem: AbstractProblem,
    original_name: str,
    parameters_names: Sequence[str] = tuple(),
    trailing_info: Optional[str] = None,
) -> str:
    """This method returns a fresh name for the problem, given a name and an iterable of names in input."""
    name_list = [original_name]
    name_list.extend(parameters_names)
    if trailing_info:
        name_list.append(trailing_info)
    new_name = "_".join(name_list)
    base_name = new_name
    count = 0
    while problem.has_name(new_name):
        new_name = f"{base_name}_{str(count)}"
        count += 1
    return new_name


def get_fresh_parameter_name(action: Action, name: str):
    """This method returns a fresh name for a parameter in the action, given a name and the action"""
    name_list: List[str] = []
    for p in action.parameters:
        name_list.append(p.name)
    count = 0
    new_name = name
    while new_name in name_list:
        new_name = f"{name}_{str(count)}"
        count += 1
    return new_name


def lift_action_instance(
    action_instance: ActionInstance,
    map: Dict["up.model.Action", Tuple["up.model.Action", List["up.model.FNode"]]],
) -> ActionInstance:
    """ "map" is a map from every action in the "grounded_problem" to the tuple
    (original_action, parameters).

    Where the grounded action is obtained by grounding
    the "original_action" with the specific "parameters".

    In a partial grounding, the parameters that are not grounded appear as their own parameter expression,
    and are filled, in order, with the actual parameters of the given action instance."""
    lifted_action, parameters = map[action_instance.action]
    actual_parameters = iter(action_instance.actual_parameters)
    return ActionInstance(
        lifted_action,
        tuple(
            next(actual_parameters) if p.is_parameter_exp() else p for p in parameters
        ),
    )


def replace_action(
    action_instance: ActionInstance,
    map: Dict["up.model.Action", Optional["up.model.Action"]],
) -> Optional[ActionInstance]:
    try:
        replaced_action = map[action_instance.action]
    except KeyError:
        raise UPUsageError(
            "The Action of the given ActionInstance does not have a valid replacement."
        )
    if replaced_action is not None:
        if type(replaced_action) is tuple:
            non_number_param = [
                a for a in action_instance.actual_parameters if str(a.type) != "Number"
            ]
            return ActionInstance(
                replaced_action[0],
                non_number_param,
                action_instance.agent,
                action_instance.motion_paths,
            )
        else:
            return ActionInstance(
                replaced_action,
                action_instance.actual_parameters,
                action_instance.agent,
                action_instance.motion_paths,
            )
    else:
        return None


def add_invariant_condition_apply_function_to_problem_expressions(
    original_problem: Problem,
    new_problem: Problem,
    condition: Optional[FNode] = None,
    function: Optional[Callable[[FNode], FNode]] = None,
) -> Dict[Action, Optional[Action]]:
    """
    This function takes the original problem, the new problem and adds to the new problem
    all the fields that involve an expression, applying the given function (the identity if it is None)
    to all expressions in the problem and adding the condition as an invariant for the whole problem;
    adding it as a final goal and as a precondition for every action. For the temporal case,
    whenever there is the possibility that a point in time is relevant, the condition is also added there.

    NOTE: The new_problem field will be modified!

    :param original_problem: The Problem acting as a base that will be modified in the new problem.
    :param new_problem: The problem created from the original problem; outside of this function the name,
        the fluents and the objects must be manually added.
    :param condition: Optionally, the condition to add in every relevant point of the Problem, making
        it de-facto an invariant.
    :param function: Optionally, the function that will be called and that creates every expression of the
        new problem.
    :return: The mapping from the actions of the new problem to the actions of the original problem;
        every action is mapped to the action it was generated from.
    """
    env = new_problem.environment
    em = env.expression_manager
    if condition is None:
        condition = em.TRUE()
    assert condition is not None
    if function is None:
        function = lambda x: x
    new_to_old: Dict[Action, Optional[Action]] = {}

    for constraint in original_problem.trajectory_constraints:
        new_problem.add_trajectory_constraint(function(constraint))

    for original_action in original_problem.actions:
        params = OrderedDict(((p.name, p.type) for p in original_action.parameters))
        if isinstance(original_action, InstantaneousAction):
            new_action: Union[InstantaneousAction, DurativeAction] = (
                InstantaneousAction(original_action.name, params, env)
            )
            assert isinstance(new_action, InstantaneousAction)
            new_cond = em.And(
                *map(function, original_action.preconditions), condition
            ).simplify()
            if new_cond.is_false():
                continue
            elif new_cond.is_and():
                for arg in new_cond.args:
                    new_action.add_precondition(arg)
            else:
                new_action.add_precondition(new_cond)
            for effect in original_action.effects:
                new_action._add_effect_instance(
                    _apply_function_to_effect(effect, function)
                )
        elif isinstance(original_action, DurativeAction):
            new_action = DurativeAction(original_action.name, params, env)
            assert isinstance(new_action, DurativeAction)
            old_duration = original_action.duration
            new_duration = DurationInterval(
                function(old_duration.lower),
                function(old_duration.upper),
                old_duration.is_left_open(),
                old_duration.is_right_open(),
            )
            new_action.set_duration_constraint(new_duration)
            for interval, cond_list in original_action.conditions.items():
                new_cond = em.And(*map(function, cond_list), condition).simplify()
                if new_cond.is_false():
                    continue
                elif new_cond.is_and():
                    for arg in new_cond.args:
                        new_action.add_condition(interval, arg)
                else:
                    new_action.add_condition(interval, new_cond)
            for timing, effects in original_action.effects.items():
                for effect in effects:
                    new_action._add_effect_instance(
                        timing, _apply_function_to_effect(effect, function)
                    )
                interval = TimePointInterval(timing)
                if interval not in new_action.conditions:
                    new_action.add_condition(interval, condition)
        else:
            raise NotImplementedError
        new_problem.add_action(new_action)
        new_to_old[new_action] = original_action

    for interval, goal_list in original_problem.timed_goals.items():
        new_goal = em.And(*map(function, goal_list), condition).simplify()
        if new_goal.is_and():
            for arg in new_goal.args:
                new_problem.add_timed_goal(interval, arg)
        else:
            new_problem.add_timed_goal(interval, new_goal)
    for timing, effects in original_problem.timed_effects.items():
        for effect in effects:
            new_problem._add_effect_instance(
                timing, _apply_function_to_effect(effect, function)
            )
        interval = TimePointInterval(timing)
        if interval not in new_problem.timed_goals:
            new_problem.add_timed_goal(interval, condition)

    new_goal = em.And(*map(function, original_problem.goals), condition).simplify()
    if new_goal.is_and():
        for arg in new_goal.args:
            new_problem.add_goal(arg)
    else:
        new_problem.add_goal(new_goal)

    for qm in original_problem.quality_metrics:
        if qm.is_minimize_action_costs():
            assert isinstance(qm, MinimizeActionCosts)
            new_costs: Dict["up.model.Action", "up.model.Expression"] = {}
            for new_a, old_a in new_to_old.items():
                if old_a is None:
                    continue
                cost = qm.get_action_cost(old_a)
                if cost is not None:
                    cost = function(cost)
                    new_costs[new_a] = cost
            new_qm: PlanQualityMetric = MinimizeActionCosts(
                new_costs, environment=new_problem.environment
            )
        elif qm.is_minimize_expression_on_final_state():
            assert isinstance(qm, MinimizeExpressionOnFinalState)
            new_qm = MinimizeExpressionOnFinalState(
                function(qm.expression), environment=new_problem.environment
            )
        elif qm.is_maximize_expression_on_final_state():
            assert isinstance(qm, MaximizeExpressionOnFinalState)
            new_qm = MaximizeExpressionOnFinalState(
                function(qm.expression), environment=new_problem.environment
            )
        elif qm.is_oversubscription():
            assert isinstance(qm, Oversubscription)
            new_goals: Dict[BoolExpression, NumericConstant] = {}
            for goal, gain in qm.goals.items():
                new_goal = function(em.And(goal, condition).simplify())
                new_goals[new_goal] = (
                    cast(Union[int, Fraction], new_goals.get(new_goal, 0)) + gain
                )
            new_qm = Oversubscription(new_goals, environment=new_problem.environment)
        elif qm.is_temporal_oversubscription():
            assert isinstance(qm, TemporalOversubscription)
            new_temporal_goals: Dict[
                Tuple["up.model.timing.TimeInterval", "up.model.BoolExpression"],
                NumericConstant,
            ] = {}
            for (interval, goal), gain in qm.goals.items():
                new_goal = function(em.And(goal, condition).simplify())
                new_temporal_goals[(interval, new_goal)] = (
                    cast(
                        Union[int, Fraction],
                        new_temporal_goals.get((interval, new_goal), 0),
                    )
                    + gain
                )
            new_qm = TemporalOversubscription(
                new_temporal_goals, environment=new_problem.environment
            )
        else:
            new_qm = qm
        new_problem.add_quality_metric(new_qm)

    for fluent, value in original_problem.initial_values.items():
        new_problem.set_initial_value(function(fluent), function(value))

    return new_to_old


def _apply_function_to_effect(
    effect: Effect, function: Callable[[FNode], FNode]
) -> Effect:
    auto_promote = effect.environment.expression_manager.auto_promote
    return Effect(
        function(effect.fluent),
        function(effect.value),
        function(effect.condition),
        effect.kind,
        tuple((exp.variable() for exp in auto_promote(effect.forall))),
    )


def updated_minimize_action_costs(
    quality_metric: PlanQualityMetric,
    new_to_old: Union[Dict[Action, Action], Dict[Action, Optional[Action]]],
    environment: Environment,
):
    """
    This method takes a `MinimizeActionCosts` `PlanQualityMetric`, a mapping from the new
    action introduced by the compiler to the old action of the problem (None if the
    new action) does not have a counterpart in the original problem) and returns the
    updated equivalent metric for the new problem. This simply changes the costs keys
    and does not alter the cost expression, so it does not cover use-cases like grounding.

    The original metric's `default` is carried over unchanged to the returned metric. Actions
    with no original counterpart (mapped to `None` in `new_to_old`) always get cost `0`, not the
    default: they are compiler-introduced bookkeeping actions (e.g. the fake actions
    `DisjunctiveConditionsRemover` adds to encode a disjunctive goal) that every valid compiled
    plan must apply, so giving them a non-zero cost would change the compiled problem's optimum.

    :param quality_metric: The `MinimizeActionCosts`metric to update.
    :param new_to_old: The action's mapping from the compiled problem to the original problem.
    :param environment: The environment of the new problem (therefore, also of the new actions).
    """
    assert isinstance(quality_metric, MinimizeActionCosts)
    new_costs: Dict["up.model.Action", "up.model.Expression"] = {}
    for new_act, old_act in new_to_old.items():
        if old_act is not None:
            new_cost = quality_metric.get_action_cost(old_act)
            if new_cost is not None:
                new_costs[new_act] = new_cost
        else:
            new_costs[new_act] = environment.expression_manager.Int(0)
    return MinimizeActionCosts(
        new_costs, default=quality_metric.default, environment=environment
    )


def remove_fluents(problem: Problem, fluents: Set[Fluent]) -> None:
    """
    Removes the given `fluents` from the given `problem`, together with their
    default values and all their `initial values`.

    This is meant to be used by a compiler on a problem it owns (typically a
    clone of the original one).

    :param problem: The `Problem` to remove the `fluents` from; modified in place.
    :param fluents: The `fluents` to remove; must all belong to the given `problem`.
    """
    for fluent in fluents:
        problem._remove_fluent(fluent)
        problem._fluents_defaults.pop(fluent, None)
    problem._initial_value = {
        fluent_exp: value
        for fluent_exp, value in problem._initial_value.items()
        if fluent_exp.fluent() not in fluents
    }


def split_all_ands(exp_list: List[FNode]) -> List[FNode]:
    """
    Helper function. Takes in input a List of FNodes and returns a list of FNodes that do not contain any AND operator as the first operator.

    :param exp_list: The List of FNodes that we want to remove AND operators from.
    :return: A list of FNodes not containing AND as the first operators such that AND(e for e in in_exp_list) is equivalent to AND(e for e in returned_list).
    """
    end_list = []
    start_list = exp_list.copy()
    while len(start_list) > 0:
        temp_list = []
        for exp in start_list:
            if exp.is_and():
                for sub_exp in exp.args:
                    temp_list.append(sub_exp)
            else:
                end_list.append(exp)
        start_list = temp_list
    return end_list


# --- INTEGERS UTILS ---


class CPSolutionCollector(cp_model.CpSolverSolutionCallback):
    """Collects all unique solutions from CP-SAT solver."""

    def __init__(self, variables: list[cp_model.IntVar]):
        cp_model.CpSolverSolutionCallback.__init__(self)
        self.__variables = variables
        self.__solutions: list[dict[str, int]] = []
        self.__seen: set[tuple[tuple[str, int], ...]] = set()  # To detect duplicates

    def on_solution_callback(self):
        solution = {str(v): self.Value(v) for v in self.__variables}
        sol_tuple = tuple(sorted(solution.items()))

        if sol_tuple not in self.__seen:
            self.__seen.add(sol_tuple)
            self.__solutions.append(solution)

    @property
    def solutions(self) -> list[dict[str, int]]:
        return self.__solutions


def requires_csp(node: FNode) -> bool:
    """
    Determines if a goal/precondition needs CP-SAT (axiom).

    Returns False for:
    - direct Boolean fluent
    - (= fluent constant)
    - (= fluent1 fluent2)
    - Boolean combinations (and/or/not)

    Returns True for:
    - Arithmetic operations (+, -, *, /)
    - Comparisons <, <=, >, >=
    - Any other that contains the previous ones
    """
    if (
        node.is_constant()
        or node.is_parameter_exp()
        or node.is_object_exp()
        or node.is_variable_exp()
    ):
        return False

    if node.is_fluent_exp():
        return False

    if node.is_equals():
        left, right = node.arg(0), node.arg(1)
        # (= fluent constant)
        if (left.is_fluent_exp() and right.is_int_constant()) or (
            right.is_fluent_exp() and left.is_int_constant()
        ):
            return False
        # (= fluent1 fluent2)
        if left.is_fluent_exp() and right.is_fluent_exp():
            return False
        # (= fluent param)
        if left.is_fluent_exp() and right.is_parameter_exp():
            return False
        # (= param fluent)
        if left.is_parameter_exp() and right.is_fluent_exp():
            return False
        # (= param constant)
        if (left.is_parameter_exp() and right.is_constant()) or (
            right.is_parameter_exp() and left.is_constant()
        ):
            return False
        # Any other form with expressions
        return True

    if node.is_not():
        inner = node.arg(0)
        if inner.is_equals():
            left, right = inner.arg(0), inner.arg(1)
            # (= fluent constant)
            if (left.is_fluent_exp() and right.is_int_constant()) or (
                right.is_fluent_exp() and left.is_int_constant()
            ):
                return False
            # (= fluent1 fluent2)
            if left.is_fluent_exp() and right.is_fluent_exp():
                return False
            # (= fluent param)
            if left.is_fluent_exp() and right.is_parameter_exp():
                return False
            # (= param fluent)
            if left.is_parameter_exp() and right.is_fluent_exp():
                return False
            # (= param constant)
            if (left.is_parameter_exp() and right.is_constant()) or (
                right.is_parameter_exp() and left.is_constant()
            ):
                return False
            # Any other form with expressions
            return True

    # Boolean combinations: recursive
    if node.is_and() or node.is_or() or node.is_not():
        return any(requires_csp(arg) for arg in node.args)

    # The rest (arithmetic, <, <=, >, >=)
    return True


def solve_with_cp_sat(variables, cp_model_obj, projection_variables=None):
    """
    Use CP-SAT solver to enumerate valid value assignments.

    Returns a list of solutions, where each solution is a dictionary
    mapping variable names to their assigned values.

    If ``projection_variables`` is given, only distinct assignments to those
    variables are enumerated.  All variables remain in the CP-SAT model, so
    they still participate in propagation and can witness satisfiability.
    """
    if projection_variables is None:
        solver = cp_model.CpSolver()
        collector = CPSolutionCollector(list(variables.values()))
        solver.parameters.enumerate_all_solutions = True
        status = solver.Solve(cp_model_obj, collector)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None
        return collector.solutions

    projection_nodes = [node for node in projection_variables if node in variables]
    projection_cp_vars = [variables[node] for node in projection_nodes]
    solver = cp_model.CpSolver()

    if not projection_cp_vars:
        status = solver.Solve(cp_model_obj)
        return [{}] if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None

    solutions = []
    while True:
        status = solver.Solve(cp_model_obj)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break
        values = tuple(solver.Value(var) for var in projection_cp_vars)
        solutions.append(
            {str(node): value for node, value in zip(projection_nodes, values)}
        )
        # Block this projection, while allowing CP-SAT to use any values for
        # non-projected witness variables in the next iteration.
        cp_model_obj.add_forbidden_assignments(projection_cp_vars, [values])
    return solutions or None


def compress_solutions(variables, solutions, problem):
    """
    Optionally compress CP-SAT solutions by grouping those differing only in
    one variable, when that variable's grouped values cover a compressible range.

    Returns a new list where each entry is either:
    - a plain solution dict {var_name: int} (unchanged), or
    - a solution dict where one variable's value is a set: {var_name: {v1, v2, ...}}.

    Callers must decide how to consume set-valued entries.
    """
    if not solutions:
        return []
    all_vars = list(solutions[0].keys())
    compressed = []
    used = set()

    def variable_diversity(v):
        return len({sol[v] for sol in solutions})

    ordered_vars = sorted(all_vars, key=variable_diversity, reverse=True)

    for var_name in ordered_vars:
        fnode = next((n for n in variables if str(n) == var_name), None)
        if fnode is None:
            continue

        # Get domain
        if fnode.is_fluent_exp():
            t = fnode.fluent().type
        elif fnode.is_parameter_exp():
            t = fnode.parameter().type
        else:
            continue

        if t.is_int_type():
            domain = set(range(t.lower_bound, t.upper_bound + 1))
        elif t.is_bool_type():
            domain = {0, 1}
        elif t.is_user_type():
            domain = set(range(len(list(problem.objects(t)))))
        else:
            continue

        groups: dict[tuple[tuple[str, int], ...], list[tuple[int, int]]] = {}
        for i, sol in enumerate(solutions):
            if i in used:
                continue
            key = tuple((k, v) for k, v in sorted(sol.items()) if k != var_name)
            groups.setdefault(key, []).append((i, sol[var_name]))

        for key, indices_vals in groups.items():
            if len(indices_vals) <= 1:
                continue
            for idx, _ in indices_vals:
                used.add(idx)

            values_set = frozenset(v for _, v in indices_vals)
            compact: dict[str, int | frozenset[int]] = dict(key)
            if values_set != domain:
                compact[var_name] = values_set
            compressed.append(compact)

    for i, sol in enumerate(solutions):
        if i not in used:
            compressed.append(sol)
    return compressed


def check_no_division(expression: FNode, context: str) -> None:
    """Reject division before simplification or finite-domain translation."""
    pending = [expression]
    seen = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.is_div():
            raise UPProblemDefinitionError(
                f"Division is not supported by the integer compilation framework "
                f"(found '{node}' in {context}). UP division may return a "
                "non-integer value; reformulate the expression without division."
            )
        pending.extend(node.args)
        if node.is_array_constant():
            pending.extend(node.array_constant_value())
        elif node.is_set_constant():
            pending.extend(node.set_constant_value())
        variables = node.variables() if node.is_forall() or node.is_exists() else ()
        if node.is_variable_exp():
            variables = (node.variable(),)
        for variable in variables:
            for bound in (variable.lower_bound, variable.upper_bound):
                if bound is not None:
                    pending.append(bound)


def check_problem_no_division(problem: Problem) -> None:
    """Check input expressions before any integer compiler can simplify them."""

    def check_effect(effect: Effect, context: str) -> None:
        for expression in (effect.fluent, effect.value, effect.condition):
            check_no_division(expression, context)
        for variable in effect.forall:
            for bound in (variable.lower_bound, variable.upper_bound):
                if bound is not None:
                    check_no_division(bound, context)

    for action in list(problem.actions) + list(problem.axioms):
        context = f"action or axiom '{action.name}'"
        if isinstance(action, InstantaneousAction):
            for expression in action.preconditions:
                check_no_division(expression, context)
            effects = action.effects
        elif isinstance(action, DurativeAction):
            check_no_division(action.duration.lower, context)
            check_no_division(action.duration.upper, context)
            for conditions in action.conditions.values():
                for expression in conditions:
                    check_no_division(expression, context)
            effects = [effect for group in action.effects.values() for effect in group]
        else:
            continue  # Unsupported action classes are checked by the compiler.
        for effect in effects:
            check_effect(effect, context)
    for expression in problem.goals:
        check_no_division(expression, "goal")
    for expression in problem.trajectory_constraints:
        check_no_division(expression, "trajectory constraint")
    for goals in problem.timed_goals.values():
        for expression in goals:
            check_no_division(expression, "timed goal")
    for effects in problem.timed_effects.values():
        for effect in effects:
            check_effect(effect, "timed effect")
    for fluent, value in problem.explicit_initial_values.items():
        check_no_division(fluent, "initial state")
        check_no_division(value, "initial state")
    for value in problem.fluents_defaults.values():
        check_no_division(value, "default initial value")
    for metric in problem.quality_metrics:
        if metric.is_minimize_action_costs():
            for value in metric.costs.values():
                check_no_division(value, "action cost")
            if metric.default is not None:
                check_no_division(metric.default, "default action cost")
        elif (
            metric.is_minimize_expression_on_final_state()
            or metric.is_maximize_expression_on_final_state()
        ):
            check_no_division(metric.expression, "final-state metric")
        elif metric.is_oversubscription():
            for goal in metric.goals:
                check_no_division(goal, "oversubscription goal")
        elif metric.is_temporal_oversubscription():
            for _, goal in metric.goals:
                check_no_division(goal, "temporal oversubscription goal")


def add_cp_constraints(
    problem: Problem,
    node: FNode,
    variables: bidict.bidict,
    model: cp_model.CpModel,
    object_to_index: dict,
) -> Any:
    if node.is_div():
        check_no_division(node, "CP-SAT translation")
    # -- Constants --
    if node.is_array_constant():
        return node.array_constant_value()
    if node.is_set_constant():
        return node.set_constant_value()
    if node.is_constant():
        return node.constant_value()

    # -- Fluents or Parameters --
    if node.is_fluent_exp() or node.is_parameter_exp():
        if node in variables:
            return variables[node]
        fluent = node.fluent() if node.is_fluent_exp() else node.parameter()
        if fluent.type.is_int_type():
            fluent_type = fluent.type
            assert isinstance(fluent_type, _IntType)
            lower, upper = fluent_type.lower_bound, fluent_type.upper_bound
            assert lower is not None and upper is not None
            var = model.new_int_var(lower, upper, str(node))
        elif fluent.type.is_user_type():
            objects = list(problem.objects(fluent.type))
            if not objects:
                raise UPProblemDefinitionError(
                    f"User type {fluent.type} has no objects, cannot create variable for fluent {fluent}"
                )
            var = model.new_int_var(0, len(objects) - 1, str(node))
            for idx, obj in enumerate(objects):
                object_to_index[(fluent.type, obj)] = idx
        else:
            var = model.new_bool_var(str(node))
        variables[node] = var
        return var

    # -- Parameters --
    if node.is_parameter_exp():
        if node in variables:
            return variables[node]
        param = node.parameter()
        assert param.type.is_user_type(), f"Parameter type {param.type} not supported"
        objects = list(problem.objects(param.type))
        if not objects:
            raise UPProblemDefinitionError(
                f"User type {param.type} has no objects, cannot create variable for parameter {param}"
            )
        var = model.new_int_var(0, len(objects) - 1, str(node))
        variables[node] = var
        return var

    # -- Equality --
    if node.is_equals():
        left_node, right_node = node.arg(0), node.arg(1)
        if left_node.type.is_user_type():
            left_var = add_cp_constraints(
                problem, left_node, variables, model, object_to_index
            )
            if right_node.is_object_exp():
                obj = right_node.object()
                object_index = object_to_index.get((left_node.type, obj))
                if object_index is not None:
                    eq_var = model.new_bool_var(f"eq_{id(node)}")
                    model.add(left_var == object_index).OnlyEnforceIf(eq_var)
                    model.add(left_var != object_index).OnlyEnforceIf(eq_var.Not())
                    return eq_var
            else:
                right_var = add_cp_constraints(
                    problem, right_node, variables, model, object_to_index
                )
                eq_var = model.new_bool_var(f"eq_{id(node)}")
                model.add(left_var == right_var).OnlyEnforceIf(eq_var)
                model.add(left_var != right_var).OnlyEnforceIf(eq_var.Not())
                return eq_var
        else:
            left = add_cp_constraints(
                problem, node.arg(0), variables, model, object_to_index
            )
            right = add_cp_constraints(
                problem, node.arg(1), variables, model, object_to_index
            )
            eq_var = model.new_bool_var(f"eq_{id(node)}")
            model.add(left == right).OnlyEnforceIf(eq_var)
            model.add(left != right).OnlyEnforceIf(eq_var.Not())
            return eq_var

    # -- AND --
    if node.is_and():
        children = [
            add_cp_constraints(problem, a, variables, model, object_to_index)
            for a in node.args
        ]
        and_var = model.new_bool_var(f"and_{id(node)}")
        model.add_bool_and(*children).OnlyEnforceIf(and_var)
        model.add_bool_or(
            [not child if isinstance(child, (bool, int)) else child.Not() for child in children]
        ).OnlyEnforceIf(and_var.Not())
        return and_var

    # -- OR --
    if node.is_or():
        children = [
            add_cp_constraints(problem, a, variables, model, object_to_index)
            for a in node.args
        ]
        or_var = model.new_bool_var(f"or_{id(node)}")
        model.add_bool_or(*children).OnlyEnforceIf(or_var)
        for child in children:
            model.add_implication(child, or_var)
        return or_var

    # -- IMPLIES --
    if node.is_implies():
        left = add_cp_constraints(
            problem, node.arg(0), variables, model, object_to_index
        )
        right = add_cp_constraints(
            problem, node.arg(1), variables, model, object_to_index
        )
        impl_var = model.new_bool_var(f"impl_{id(node)}")
        model.add_bool_or(left.Not(), right).OnlyEnforceIf(impl_var)
        model.add(left == 1).OnlyEnforceIf(impl_var.Not())
        model.add(right == 0).OnlyEnforceIf(impl_var.Not())
        return impl_var

    # -- IFF --
    if node.is_iff():
        left = add_cp_constraints(
            problem, node.arg(0), variables, model, object_to_index
        )
        right = add_cp_constraints(
            problem, node.arg(1), variables, model, object_to_index
        )
        iff_var = model.new_bool_var(f"iff_{id(node)}")
        model.add(left == right).OnlyEnforceIf(iff_var)
        model.add(left != right).OnlyEnforceIf(iff_var.Not())
        return iff_var

    # -- NOT --
    if node.is_not():
        inner = add_cp_constraints(
            problem, node.arg(0), variables, model, object_to_index
        )
        not_var = model.new_bool_var(f"not_{id(node)}")
        model.add(not_var == (1 - inner))
        return not_var

    # -- LT --
    if node.is_lt():
        left = add_cp_constraints(
            problem, node.arg(0), variables, model, object_to_index
        )
        right = add_cp_constraints(
            problem, node.arg(1), variables, model, object_to_index
        )
        lt_var = model.new_bool_var(f"lt_{id(node)}")
        model.add(left < right).OnlyEnforceIf(lt_var)
        model.add(left >= right).OnlyEnforceIf(lt_var.Not())
        return lt_var

    # -- LE --
    if node.is_le():
        left = add_cp_constraints(
            problem, node.arg(0), variables, model, object_to_index
        )
        right = add_cp_constraints(
            problem, node.arg(1), variables, model, object_to_index
        )
        le_var = model.new_bool_var(f"le_{id(node)}")
        model.add(left <= right).OnlyEnforceIf(le_var)
        model.add(left > right).OnlyEnforceIf(le_var.Not())
        return le_var

    # -- PLUS --
    if node.is_plus():
        return sum(
            add_cp_constraints(problem, a, variables, model, object_to_index)
            for a in node.args
        )

    # -- MINUS --
    if node.is_minus():
        args = [
            add_cp_constraints(problem, a, variables, model, object_to_index)
            for a in node.args
        ]
        return args[0] if len(args) == 1 else args[0] - sum(args[1:])

    # -- TIMES --
    if node.is_times():
        args = [
            add_cp_constraints(problem, a, variables, model, object_to_index)
            for a in node.args
        ]
        result = args[0]
        for arg in args[1:]:
            if isinstance(result, int) and isinstance(arg, int):
                result = result * arg
            elif isinstance(result, int):
                result = arg * result
            elif isinstance(arg, int):
                result = result * arg
            else:
                lb = min(
                    result.Proto().domain[0] * arg.Proto().domain[0],
                    result.Proto().domain[0] * arg.Proto().domain[-1],
                    result.Proto().domain[-1] * arg.Proto().domain[0],
                    result.Proto().domain[-1] * arg.Proto().domain[-1],
                )
                ub = max(
                    result.Proto().domain[0] * arg.Proto().domain[0],
                    result.Proto().domain[0] * arg.Proto().domain[-1],
                    result.Proto().domain[-1] * arg.Proto().domain[0],
                    result.Proto().domain[-1] * arg.Proto().domain[-1],
                )
                temp = model.new_int_var(lb, ub, f"mult_{id(node)}")
                model.add_multiplication_equality(temp, result, arg)
                result = temp
        return result

    # -- COUNT --
    if node.is_count():
        # Sum of boolean children equals the count
        children = [
            add_cp_constraints(problem, a, variables, model, object_to_index)
            for a in node.args
        ]
        n = len(children)
        count_var = model.new_int_var(0, n, f"count_{id(node)}")
        model.add(count_var == sum(children))
        return count_var

    if node.is_forall() or node.is_exists():
        # Expand quantifier into AND (forall) or OR (exists) of instantiations
        import itertools

        variables_list = list(node.variables())
        body = node.arg(0)
        em = problem.environment.expression_manager

        # Compute all combinations of values for the quantifier variables
        value_lists: List[List[FNode]] = []
        for variable in variables_list:
            assert variable.lower_bound is None and variable.upper_bound is None, (
                "Compile bounded integer variables with INT_PARAMETERS_AND_VARIABLES_REMOVING "
                "before translating quantifiers to CP-SAT."
            )
            var_type = variable.type
            if var_type.is_user_type():
                values = [em.ObjectExp(obj) for obj in problem.objects(var_type)]
            elif var_type.is_int_type():
                assert isinstance(var_type, _IntType)
                lower, upper = var_type.lower_bound, var_type.upper_bound
                assert lower is not None and upper is not None
                values = [em.Int(value) for value in range(lower, upper + 1)]
            else:
                raise NotImplementedError(
                    f"Cannot expand quantifier over variable of type {var_type}"
                )
            value_lists.append(values)

        # For each combination, substitute variables in body and compile
        instantiations = []
        for combination in itertools.product(*value_lists):
            # Build substitution mapping
            subs: Dict[Expression, Expression] = dict(zip(variables_list, combination))
            substituted = body.substitute(subs).simplify()
            instantiations.append(substituted)

        # Compile each instantiation as CP-SAT constraint
        child_vars = [
            add_cp_constraints(problem, inst, variables, model, object_to_index)
            for inst in instantiations
        ]

        # Combine: AND for forall, OR for exists
        if node.is_forall():
            result_var = model.new_bool_var(f"forall_{id(node)}")
            model.add_bool_and(child_vars).OnlyEnforceIf(result_var)
            model.add_bool_or([v.Not() for v in child_vars]).OnlyEnforceIf(
                result_var.Not()
            )
        else:  # exists
            result_var = model.new_bool_var(f"exists_{id(node)}")
            model.add_bool_or(child_vars).OnlyEnforceIf(result_var)
            model.add_bool_and([v.Not() for v in child_vars]).OnlyEnforceIf(
                result_var.Not()
            )

        variables[node] = result_var
        return result_var

    raise NotImplementedError(
        f"Node type {node.node_type} not implemented in CP-SAT translation"
    )


def add_effect_bounds_constraints(
    problem: Problem,
    variables: bidict.bidict,
    model: cp_model.CpModel,
    effects: List[Effect],
    object_to_index: dict,
    register_condition_vars: bool = False,
):
    for effect in effects:
        if register_condition_vars:
            # Fluents written by the action - don't want them as free variables
            written_fluents = {str(effect.fluent) for effect in effects}

            if effect.condition is not None and not effect.condition.is_true():
                if requires_csp(effect.condition):
                    # Only adding variables that aren't written by the action
                    for fnode in get_fluent_exps_in_expression(effect.condition):
                        if str(fnode) not in written_fluents:
                            add_cp_constraints(
                                problem, fnode, variables, model, object_to_index
                            )

        fluent = effect.fluent.fluent()
        if not fluent.type.is_int_type():
            continue

        fluent_type = fluent.type
        assert isinstance(fluent_type, _IntType)
        lb, ub = fluent_type.lower_bound, fluent_type.upper_bound

        if effect.is_increase() or effect.is_decrease():
            # Increments and decrements depend on the previous value of the
            # target fluent, so it must be part of the CP-SAT model.
            fluent_var = add_cp_constraints(
                problem, effect.fluent, variables, model, object_to_index
            )
            try:
                delta = effect.value.constant_value()
                result_expr = (
                    fluent_var + delta if effect.is_increase() else fluent_var - delta
                )
            except:
                delta_expr = add_cp_constraints(
                    problem, effect.value, variables, model, object_to_index
                )
                result_expr = (
                    fluent_var + delta_expr
                    if effect.is_increase()
                    else fluent_var - delta_expr
                )

            if effect.condition is not None and not effect.condition.is_true():
                cond_var = add_cp_constraints(
                    problem, effect.condition, variables, model, object_to_index
                )
                model.add(result_expr >= lb).OnlyEnforceIf(cond_var)
                model.add(result_expr <= ub).OnlyEnforceIf(cond_var)
            else:
                model.add(result_expr >= lb)
                model.add(result_expr <= ub)

        else:
            # An assignment can copy a value from a wider integer fluent as
            # well as evaluate arithmetic.  In both cases the assigned value
            # must belong to the target fluent's declared range.
            expr = add_cp_constraints(
                problem, effect.value, variables, model, object_to_index
            )
            if effect.condition is not None and not effect.condition.is_true():
                if effect.condition.is_false():
                    continue
                cond_var = add_cp_constraints(
                    problem, effect.condition, variables, model, object_to_index
                )
                model.add(expr >= lb).OnlyEnforceIf(cond_var)
                model.add(expr <= ub).OnlyEnforceIf(cond_var)
            else:
                model.add(expr >= lb)
                model.add(expr <= ub)


def evaluate_with_solution(
    problem,
    expr: FNode,
    solution: dict,
) -> FNode:
    """Evaluate expression with a specific variable assignment.
    Returns TRUE/FALSE if fully evaluated, partially evaluated expression otherwise."""
    em = problem.environment.expression_manager

    if expr.is_constant():
        return expr

    if expr.is_fluent_exp():
        var_name = str(expr)
        if var_name in solution:
            value = solution[var_name]
            # Compressed value: cannot fully evaluate; return expression as-is
            if isinstance(value, (frozenset, set)):
                return expr
            fluent = expr.fluent()
            if fluent.type.is_int_type():
                return em.Int(value)
            elif fluent.type.is_user_type():
                # value is an index into the type's objects
                objects = list(problem.objects(fluent.type))
                if 0 <= value < len(objects):
                    return em.ObjectExp(objects[value])
                return expr  # fallback, invalid index
            elif fluent.type.is_bool_type():
                return em.TRUE() if value else em.FALSE()
            return expr
        return expr  # not in solution

    if expr.is_plus():
        args = [evaluate_with_solution(problem, arg, solution) for arg in expr.args]
        if all(a.is_int_constant() for a in args):
            return em.Int(sum(a.int_constant_value() for a in args))
        return em.Plus(args)

    if expr.is_minus():
        args = [evaluate_with_solution(problem, arg, solution) for arg in expr.args]
        if all(a.is_int_constant() for a in args):
            result = (
                args[0].int_constant_value()
                - sum(a.int_constant_value() for a in args[1:])
                if len(args) > 1
                else -args[0].int_constant_value()
            )
            return em.Int(result)
        return (
            em.Minus(args[0], args[1])
            if len(args) == 2
            else em.Minus(args[0], em.Plus(args[1:]))
        )

    if expr.is_times():
        args = [evaluate_with_solution(problem, arg, solution) for arg in expr.args]
        if all(a.is_int_constant() for a in args):
            result = 1
            for a in args:
                result *= a.int_constant_value()
            return em.Int(result)
        return em.Times(args)

    if expr.is_div():
        check_no_division(expr, "integer expression evaluation")

    if expr.is_le():
        args = [evaluate_with_solution(problem, arg, solution) for arg in expr.args]
        if all(a.is_int_constant() for a in args):
            return (
                em.TRUE()
                if args[0].int_constant_value() <= args[1].int_constant_value()
                else em.FALSE()
            )
        return em.LE(args[0], args[1])

    if expr.is_lt():
        args = [evaluate_with_solution(problem, arg, solution) for arg in expr.args]
        if all(a.is_int_constant() for a in args):
            return (
                em.TRUE()
                if args[0].int_constant_value() < args[1].int_constant_value()
                else em.FALSE()
            )
        return em.LT(args[0], args[1])

    if expr.is_equals():
        args = [evaluate_with_solution(problem, arg, solution) for arg in expr.args]
        if all(a.is_int_constant() for a in args):
            return (
                em.TRUE()
                if args[0].int_constant_value() == args[1].int_constant_value()
                else em.FALSE()
            )
        return em.Equals(args[0], args[1])

    if expr.is_not():
        v = evaluate_with_solution(problem, expr.arg(0), solution)
        if v == em.TRUE():
            return em.FALSE()
        if v == em.FALSE():
            return em.TRUE()
        return em.Not(v)

    if expr.is_and():
        args = [evaluate_with_solution(problem, arg, solution) for arg in expr.args]
        if any(a == em.FALSE() for a in args):
            return em.FALSE()
        remaining = [a for a in args if a != em.TRUE()]
        if not remaining:
            return em.TRUE()
        return em.And(remaining) if len(remaining) > 1 else remaining[0]

    if expr.is_or():
        args = [evaluate_with_solution(problem, arg, solution) for arg in expr.args]
        if any(a == em.TRUE() for a in args):
            return em.TRUE()
        remaining = [a for a in args if a != em.FALSE()]
        if not remaining:
            return em.FALSE()
        return em.Or(remaining) if len(remaining) > 1 else remaining[0]

    return expr


def get_fluent_exps_in_expression(node: FNode) -> set:
    """Get all fluent expressions that appear in an expression."""
    result = set()
    if node.is_fluent_exp():
        result.add(node)
    for arg in node.args:
        result.update(get_fluent_exps_in_expression(arg))
    return result


def get_params_in_expression(node):
    params = set()
    if node.is_parameter_exp():
        params.add(node.parameter())
        return params
    for a in node.args:
        params.update(get_params_in_expression(a))
    return params


def remove_write_only_fluents(problem: Problem) -> Problem:
    """
    Remove fluents that never appear in preconditions, goals, effect conditions,
    effect values, or axioms. Only instantaneous actions are supported.
    """
    read_fluent_names = set()

    for action in problem.actions:
        assert isinstance(action, InstantaneousAction), (
            "Removing write-only fluents supports only instantaneous actions."
        )
        # Preconditions
        for prec in action.preconditions:
            for f in get_fluent_exps_in_expression(prec):
                read_fluent_names.add(f.fluent().name)
        # Effect conditions and values
        for effect in action.effects:
            if effect.condition is not None:
                for f in get_fluent_exps_in_expression(effect.condition):
                    read_fluent_names.add(f.fluent().name)
            if effect.value is not None:
                for f in get_fluent_exps_in_expression(effect.value):
                    read_fluent_names.add(f.fluent().name)

    # Goals
    for goal in problem.goals:
        for f in get_fluent_exps_in_expression(goal):
            read_fluent_names.add(f.fluent().name)

    # Axioms
    for axiom in problem.axioms:
        for prec in axiom.preconditions:
            for f in get_fluent_exps_in_expression(prec):
                read_fluent_names.add(f.fluent().name)
        for effect in axiom.effects:
            if effect.condition is not None:
                for f in get_fluent_exps_in_expression(effect.condition):
                    read_fluent_names.add(f.fluent().name)
            if effect.value is not None:
                for f in get_fluent_exps_in_expression(effect.value):
                    read_fluent_names.add(f.fluent().name)

    write_only_names = {
        fluent.name
        for fluent in problem.fluents
        if fluent.name not in read_fluent_names
    }

    if not write_only_names:
        return problem

    new_problem = problem.clone()
    new_problem.clear_fluents()
    new_problem.clear_actions()
    new_problem.explicit_initial_values.clear()

    for fluent in problem.fluents:
        if fluent.name not in write_only_names:
            default = problem.fluents_defaults.get(fluent)
            new_problem.add_fluent(fluent, default_initial_value=default)

    for k, v in problem.explicit_initial_values.items():
        if k.fluent().name not in write_only_names:
            new_problem.set_initial_value(k, v)

    for action in problem.actions:
        assert isinstance(action, InstantaneousAction)
        new_action = action.clone()
        effects_to_keep = [
            e
            for e in new_action.effects
            if e.fluent.fluent().name not in write_only_names
        ]
        if not effects_to_keep:
            continue
        new_action.effects.clear()
        for e in effects_to_keep:
            new_action._add_effect_instance(e)
        new_problem.add_action(new_action)

    return new_problem


def get_scalar_solution_value(solution, key):
    """Get value from solution; return None if key absent or value is compressed."""
    val = solution.get(key)
    if val is None or isinstance(val, (frozenset, set)):
        return None
    return val

# --- INCREMENTS UTILS ---


def combine_increments(
    em: "up.model.ExpressionManager", terms: List[Tuple[Union[int, FNode], FNode]]
) -> List[Tuple[Union[int, FNode], FNode]]:
    """Sum the increments (delta, condition) of one fluent in one action.
    """
    totals: Dict[Union[int, FNode], FNode] = {0: em.TRUE()}
    for delta, condition in terms:
        next_totals: Dict[Union[int, FNode], FNode] = {}
        for total, guard in totals.items():
            for change, branch in ((0, em.Not(condition)), (delta, condition)):
                enabled = em.And(guard, branch).simplify()
                if enabled.is_false():
                    continue
                if isinstance(total, int) and isinstance(change, int):
                    new_total = total + change
                else:
                    new_total = em.Plus(total, change).simplify()
                next_totals[new_total] = em.Or(
                    next_totals.get(new_total, em.FALSE()), enabled
                ).simplify()
        totals = next_totals
    return list(totals.items())

def membership_writes(
    em: "up.model.ExpressionManager", fluent: FNode, effects: List[Effect]
) -> Tuple[List[FNode], List[FNode]]:
    """
    Return the conditions under which the effects set a Boolean fluent expression to true and to false, as two lists.
    An effect on the same fluent with other arguments writes ``fluent`` when their arguments are equal.
    """
    enabled_true = []
    enabled_false = []
    for effect in effects:
        if effect.fluent.fluent() != fluent.fluent():
            continue
        matches = em.And(
            [em.Equals(a, b) for a, b in zip(effect.fluent.args, fluent.args)]
        )
        condition = em.And(effect.condition, matches).simplify()
        if condition.is_false():
            continue
        enabled_true.append(em.And(condition, effect.value))
        enabled_false.append(em.And(condition, em.Not(effect.value)))
    return enabled_true, enabled_false

def conditions_may_hold_together(
    problem: Problem, first: FNode, second: FNode
) -> bool:
    """Return whether some state satisfies both conditions (True when unsure)."""
    both = problem.environment.expression_manager.And(first, second).simplify()
    if both.is_bool_constant():
        return both.bool_constant_value()
    variables: bidict.bidict = bidict.bidict()
    model = cp_model.CpModel()
    try:
        var = add_cp_constraints(problem, both, variables, model, {})
    except (NotImplementedError, UPProblemDefinitionError):
        return True
    if isinstance(var, (bool, int)):
        return bool(var)
    model.add(var == 1)
    return solve_with_cp_sat(variables, model, []) is not None

def guard_conflicting_assignments(
    problem: Problem, action: InstantaneousAction
) -> InstantaneousAction:
    """Make the action not applicable when two of its effects conflict."""
    em = problem.environment.expression_manager

    def root(node: FNode) -> FNode:
        while not node.is_fluent_exp():
            node = node.arg(0)
        return node

    def is_set_update(effect: Effect) -> bool:
        value = effect.value
        return (
            effect.fluent.type.is_set_type()
            and (value.is_set_add() or value.is_set_remove())
            and value.arg(0) == effect.fluent
        )

    effects = [
        e
        for e in action.effects
        if not e.fluent.type.is_bool_type() and not e.fluent.type.is_derived_bool_type()
    ]
    guards = []
    for e1, e2 in itertools.combinations(effects, 2):
        if root(e1.fluent).fluent() != root(e2.fluent).fluent():
            continue
        assign1 = e1.is_assignment() and not is_set_update(e1)
        assign2 = e2.is_assignment() and not is_set_update(e2)
        if not (assign1 or assign2):
            if not (is_set_update(e1) and is_set_update(e2)) or (
                    e1.value.is_set_add() == e2.value.is_set_add()
            ):
                continue  # increments are summed, additions (or removals) on a set combine
            # An addition and a removal on the same set conflict for the same element
            different = em.Equals(e1.value.arg(1), e2.value.arg(1))
        elif assign1 and assign2:
            if e1.value == e2.value:
                continue
            if e1.value.is_constant() and e2.value.is_constant():
                different = em.TRUE()
            else:
                different = em.Not(em.Equals(e1.value, e2.value))
        else:
            different = em.TRUE()  # an assignment with an increment or a set update
        if e1.fluent.is_fluent_exp() and e2.fluent.is_fluent_exp():
            if any(
                a.is_constant() and b.is_constant() and a != b
                for a, b in zip(e1.fluent.args, e2.fluent.args)
            ):
                continue
            same_place = em.And(
                [em.Equals(a, b) for a, b in zip(e1.fluent.args, e2.fluent.args) if a != b]
            )
        elif e1.fluent == e2.fluent:
            same_place = em.TRUE()
        else:
            raise UPProblemDefinitionError(
                f"Cannot check whether {e1} and {e2} in action {action.name} write "
                "the same location."
            )
        if e1.forall or e2.forall:
            raise UPProblemDefinitionError(
                f"Cannot check whether {e1} and {e2} in action {action.name} "
                "conflict, as one of them has a forall."
            )
        conflict = em.And(e1.condition, e2.condition, same_place, different).simplify()
        if conflict.is_false() or not conditions_may_hold_together(
            problem, em.And(e1.condition, same_place).simplify(), e2.condition
        ):
            continue
        guards.append(em.Not(conflict).simplify())
    if not guards:
        return action
    new_action = action.clone()
    for guard in guards:
        new_action.add_precondition(guard)
    return new_action

def merge_increments(
    problem: Problem, action: InstantaneousAction
) -> InstantaneousAction:
    """Replace the increases and decreases of each fluent by their sum."""
    em = problem.environment.expression_manager
    groups: Dict[FNode, List[Effect]] = {}
    for effect in action.effects:
        if (effect.is_increase() or effect.is_decrease()) and not effect.forall:
            groups.setdefault(effect.fluent, []).append(effect)
    to_merge = {
        fluent: effects
        for fluent, effects in groups.items()
        if any(
            conditions_may_hold_together(problem, a.condition, b.condition)
            for a, b in itertools.combinations(effects, 2)
        )
    }
    if not to_merge:
        return action

    new_action = action.clone()
    new_action.clear_effects()
    for effect in action.effects:
        if not any(effect is e for effects in to_merge.values() for e in effects):
            new_action._add_effect_instance(effect)
    if action.simulated_effect is not None:
        new_action.set_simulated_effect(action.simulated_effect)

    for fluent, effects in to_merge.items():
        terms = []
        for effect in effects:
            amount = effect.value.simplify()
            if amount.is_int_constant():
                delta = amount.int_constant_value()
                delta = delta if effect.is_increase() else -delta
            else:
                delta = amount if effect.is_increase() else em.Times(-1, amount)
            terms.append((delta, effect.condition))
        lower, upper = fluent.type.lower_bound, fluent.type.upper_bound
        for total, condition in combine_increments(em, terms):
            if total == 0:
                continue
            if not isinstance(total, int):
                # The compiler checks the bounds of a total that is not a constant
                new_action.add_increase_effect(fluent, total, condition)
            elif lower is not None and upper is not None and abs(total) > upper - lower:
                new_action.add_precondition(em.Not(condition).simplify())
            elif total > 0:
                new_action.add_increase_effect(fluent, total, condition)
            else:
                new_action.add_decrease_effect(fluent, -total, condition)
    return new_action