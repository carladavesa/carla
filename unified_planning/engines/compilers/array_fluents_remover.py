# Copyright 2021-2023 AIPlan4EU project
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
"""This module defines the array fluents remover class."""

from itertools import product
import unified_planning as up
import unified_planning.engines as engines
from unified_planning import model
from unified_planning.engines.mixins.compiler import CompilationKind, CompilerMixin
from unified_planning.engines.results import CompilerResult
from unified_planning.exceptions import UPProblemDefinitionError
from unified_planning.model import (
    Problem,
    Action,
    ProblemKind,
    InstantaneousAction,
    FNode,
    Object,
    Parameter,
    Fluent,
    Type,
    OperatorKind,
    Effect,
    Axiom,
)
from unified_planning.model.problem_kind_versioning import LATEST_PROBLEM_KIND_VERSION
from unified_planning.model.types import _ArrayType
from unified_planning.model.fluent import get_all_fluent_exp
from unified_planning.engines.compilers.utils import (
    replace_action,
    updated_minimize_action_costs,
    get_fresh_name,
)
from typing import Dict, List, Optional, Tuple, OrderedDict, Union, Set
from functools import partial
from unified_planning.shortcuts import FALSE, UserType, TRUE


class ArrayFluentsRemover(engines.engine.Engine, CompilerMixin):
    """
    Array fluents remover class: this class offers the capability to transform
    a :class:`~unified_planning.model.Problem` with array fluents into an equivalent
    `Problem` without them, by replacing every array fluent with a set of indexed
    fluents (one per array position) parameterized by an `Index` :class:`~unified_planning.model.Type`.

    Array accesses are resolved to the corresponding indexed fluent, and array-level
    assignments and comparisons are expanded position by position. Array assignments
    require matching undefined positions; incompatible conditional assignments add
    a guard preventing their condition, and incompatible unconditional assignments
    discard the action. Array equality is false for different undefined positions
    and otherwise compares the defined elements, including in nested arrays.
    Out-of-bounds and undefined-position accesses are handled according to the
    compiler's mode: in
    `strict` mode they abort the compilation, while in `permissive` mode the
    undefinedness is propagated following the operator semantics.

    This `Compiler` supports only the `ARRAY_FLUENTS_REMOVING` :class:`~unified_planning.engines.CompilationKind`.
    Only problems with instantaneous actions are supported.
    """

    def __init__(self, mode: str = "strict"):
        engines.engine.Engine.__init__(self)
        CompilerMixin.__init__(self, CompilationKind.ARRAY_FLUENTS_REMOVING)
        self.mode = mode
        self.domains: Dict[str, List[Tuple[int, ...]]] = {}
        self.undefined_positions: Dict[str, Set[Tuple[int, ...]]] = {}
        self._index_objects_cache: Dict[int, Object] = {}

    @property
    def name(self):
        return "afr"

    @staticmethod
    def supported_kind() -> ProblemKind:
        supported_kind = ProblemKind(version=LATEST_PROBLEM_KIND_VERSION)
        supported_kind.set_problem_class("ACTION_BASED")
        supported_kind.set_typing("FLAT_TYPING")
        supported_kind.set_typing("HIERARCHICAL_TYPING")
        supported_kind.set_parameters("BOOL_FLUENT_PARAMETERS")
        supported_kind.set_parameters("BOUNDED_INT_FLUENT_PARAMETERS")
        supported_kind.set_parameters("BOOL_ACTION_PARAMETERS")
        supported_kind.set_parameters("REAL_ACTION_PARAMETERS")
        supported_kind.set_numbers("BOUNDED_TYPES")
        supported_kind.set_problem_type("SIMPLE_NUMERIC_PLANNING")
        supported_kind.set_problem_type("GENERAL_NUMERIC_PLANNING")
        supported_kind.set_fluents_type("INT_FLUENTS")
        supported_kind.set_fluents_type("REAL_FLUENTS")
        supported_kind.set_fluents_type("ARRAY_FLUENTS")
        supported_kind.set_fluents_type("SET_FLUENTS")
        supported_kind.set_fluents_type("OBJECT_FLUENTS")
        supported_kind.set_fluents_type("DERIVED_FLUENTS")
        supported_kind.set_conditions_kind("NEGATIVE_CONDITIONS")
        supported_kind.set_conditions_kind("DISJUNCTIVE_CONDITIONS")
        supported_kind.set_conditions_kind("EQUALITIES")
        supported_kind.set_conditions_kind("EXISTENTIAL_CONDITIONS")
        supported_kind.set_conditions_kind("UNIVERSAL_CONDITIONS")
        supported_kind.set_conditions_kind("COUNTING")
        supported_kind.set_effects_kind("CONDITIONAL_EFFECTS")
        supported_kind.set_effects_kind("INCREASE_EFFECTS")
        supported_kind.set_effects_kind("DECREASE_EFFECTS")
        supported_kind.set_effects_kind("STATIC_FLUENTS_IN_BOOLEAN_ASSIGNMENTS")
        supported_kind.set_effects_kind("STATIC_FLUENTS_IN_NUMERIC_ASSIGNMENTS")
        supported_kind.set_effects_kind("STATIC_FLUENTS_IN_OBJECT_ASSIGNMENTS")
        supported_kind.set_effects_kind("FLUENTS_IN_BOOLEAN_ASSIGNMENTS")
        supported_kind.set_effects_kind("FLUENTS_IN_NUMERIC_ASSIGNMENTS")
        supported_kind.set_effects_kind("FLUENTS_IN_OBJECT_ASSIGNMENTS")
        supported_kind.set_effects_kind("FORALL_EFFECTS")
        supported_kind.set_simulated_entities("SIMULATED_EFFECTS")
        supported_kind.set_constraints_kind("STATE_INVARIANTS")
        supported_kind.set_constraints_kind("TRAJECTORY_CONSTRAINTS")
        supported_kind.set_quality_metrics("ACTIONS_COST")
        supported_kind.set_actions_cost_kind("STATIC_FLUENTS_IN_ACTIONS_COST")
        supported_kind.set_actions_cost_kind("FLUENTS_IN_ACTIONS_COST")
        supported_kind.set_quality_metrics("PLAN_LENGTH")
        supported_kind.set_quality_metrics("OVERSUBSCRIPTION")
        supported_kind.set_quality_metrics("FINAL_VALUE")
        supported_kind.set_actions_cost_kind("INT_NUMBERS_IN_ACTIONS_COST")
        supported_kind.set_actions_cost_kind("REAL_NUMBERS_IN_ACTIONS_COST")
        supported_kind.set_oversubscription_kind("INT_NUMBERS_IN_OVERSUBSCRIPTION")
        supported_kind.set_oversubscription_kind("REAL_NUMBERS_IN_OVERSUBSCRIPTION")
        return supported_kind

    @staticmethod
    def supports(problem_kind):
        return problem_kind <= ArrayFluentsRemover.supported_kind()

    @staticmethod
    def supports_compilation(compilation_kind: CompilationKind) -> bool:
        return compilation_kind == CompilationKind.ARRAY_FLUENTS_REMOVING

    @staticmethod
    def resulting_problem_kind(
        problem_kind: ProblemKind, compilation_kind: Optional[CompilationKind] = None
    ) -> ProblemKind:
        new_kind = problem_kind.clone()
        new_kind.unset_fluents_type("ARRAY_FLUENTS")
        if problem_kind.has_conditional_effects():
            # Invalid conditional assignments introduce guards on the action.
            new_kind.set_conditions_kind("NEGATIVE_CONDITIONS")
            if problem_kind.has_forall_effects():
                new_kind.set_conditions_kind("UNIVERSAL_CONDITIONS")
        return new_kind

    # ==================== UTILITY METHODS ====================

    def _undefined_access(self, node):
        """
        Handle an out-of-bounds or undefined array access according to the mode.
        - strict: aborts compilation (out-of-bounds is not allowed).
        - permissive: returns None, so undefinedness propagates following the operator semantics.
        """
        if self.mode == "strict":
            raise UPProblemDefinitionError(
                f"Out-of-bounds or undefined array access '{node}' is not allowed in strict mode."
            )
        return None

    def _get_index_object(self, problem: Problem, n: int) -> Object:
        """Get or create index object i{n} with caching."""
        if n in self._index_objects_cache:
            return self._index_objects_cache[n]

        obj_name = f"i{n}"
        if not problem.has_object(obj_name):
            obj = Object(obj_name, UserType("Index"))
            problem.add_object(obj)
            self._index_objects_cache[n] = obj
            return obj

        obj = problem.object(obj_name)
        self._index_objects_cache[n] = obj
        return obj

    # ==================== EXPRESSION TRANSFORMATION ====================

    def _transform_fluent_exp(
        self, old_problem: Problem, new_problem: Problem, node: FNode
    ) -> Union[FNode, None]:
        """Transform fluent expression, handling arrays."""
        if node.fluent() in self._undefined_derived:
            return None  # Derived fluent whose axioms are all undefined
        new_args = []
        for arg in node.args:
            transformed = self._transform_expression(old_problem, new_problem, arg)
            if transformed is None:
                return None
            new_args.append(transformed)

        # Regular fluent
        result = node.fluent()(*new_args)
        return result

    def _expand_array_expression(
        self, old_problem: Problem, new_problem: Problem, node: FNode
    ) -> Optional[Tuple[Dict[Tuple[int, ...], FNode], Set[Tuple[int, ...]]]]:
        """Return scalar elements and undefined positions relative to ``node``.

        None means the selected value itself is undefined. An array containing
        only undefined positions still has a defined value and returns an empty
        element mapping. Undefined subarrays are recorded at their own depth.
        """
        base, indices = self._unpack_array_access(node)
        if not (base.is_fluent_exp() or base.is_array_constant()):
            raise UPProblemDefinitionError(
                f"Unsupported array expression in AFR: {node}"
            )
        array_type = base.type
        undefined = (
            self.undefined_positions[base.fluent().name]
            if base.is_fluent_exp()
            else set()
        )
        prefix = ()
        for index in indices:
            assert isinstance(array_type, _ArrayType)
            if index < 0 or index >= array_type.size:
                return self._undefined_access(node)
            prefix += (index,)
            if prefix in undefined:
                return self._undefined_access(node)
            array_type = array_type.elements_type

        elements: Dict[Tuple[int, ...], FNode] = {}
        holes: Set[Tuple[int, ...]] = set()
        if base.is_array_constant():
            value = self._get_element_value(base, tuple(indices))

            def visit_constant(value, position):
                if value.is_array_constant():
                    for i, element in enumerate(value.array_constant_value()):
                        visit_constant(element, position + (i,))
                else:
                    transformed = self._transform_expression(
                        old_problem, new_problem, value
                    )
                    if transformed is None:
                        holes.add(position)
                    else:
                        elements[position] = transformed

            visit_constant(value, ())
        else:
            params = [
                self._transform_expression(old_problem, new_problem, arg)
                for arg in base.args
            ]
            if any(arg is None for arg in params):
                return None
            fluent = new_problem.fluent(base.fluent().name)

            def visit_fluent(value_type, position):
                full_position = prefix + position
                if full_position in undefined:
                    holes.add(position)
                elif value_type.is_array_type():
                    for i in range(value_type.size):
                        visit_fluent(value_type.elements_type, position + (i,))
                else:
                    objects = [
                        self._get_index_object(new_problem, i) for i in full_position
                    ]
                    elements[position] = fluent(*(objects + params))

            visit_fluent(array_type, ())
        return elements, holes

    def _transform_array_comparison(self, old_problem, new_problem, node):
        """Compare undefined positions, then the defined scalar elements."""
        left = self._expand_array_expression(old_problem, new_problem, node.arg(0))
        right = self._expand_array_expression(old_problem, new_problem, node.arg(1))
        if left is None or right is None:
            return None
        left_elements, left_holes = left
        right_elements, right_holes = right
        em = new_problem.environment.expression_manager
        if left_holes != right_holes or left_elements.keys() != right_elements.keys():
            return em.FALSE()
        return em.And(
            em.EqualsOrIff(value, right_elements[position])
            for position, value in left_elements.items()
        ).simplify()

    def _handle_none_args(
        self, node_type: OperatorKind, args: List
    ) -> Union[List[FNode], None]:
        """Handle undefined (None) values in arguments based on operator semantics."""
        if None not in args:
            return args
        if node_type in {OperatorKind.OR, OperatorKind.COUNT, OperatorKind.EXISTS}:
            filtered = [arg for arg in args if arg is not None]
            return filtered if filtered else None
        elif node_type == OperatorKind.IMPLIES:
            if args[1] is None and args[0] is not None:
                return [args[0], FALSE()]
            return [TRUE(), args[1]] if args[1] is not None else None
        else:
            return None

    def _transform_quantifier(
        self, old_problem: Problem, new_problem: Problem, node: FNode
    ) -> Optional[FNode]:
        """Transform quantifier expression."""
        new_args = [
            self._transform_expression(old_problem, new_problem, arg)
            for arg in node.args
        ]
        defined_args = self._handle_none_args(node.node_type, new_args)
        if defined_args is None:
            return None

        em = old_problem.environment.expression_manager
        return em.create_node(
            node.node_type, tuple(defined_args), tuple(node.variables())
        ).simplify()

    def _transform_array_access(self, old_problem, new_problem, node):
        """Resolve a scalar access, including accesses to constant arrays."""
        if node.type.is_array_type():
            raise UPProblemDefinitionError(
                f"Array-valued access must be expanded in its enclosing operation: {node}"
            )
        expanded = self._expand_array_expression(old_problem, new_problem, node)
        return None if expanded is None else expanded[0].get(())

    def _transform_expression(
        self, old_problem: Problem, new_problem: Problem, node: FNode
    ) -> Union[FNode, None]:
        """Transform expression by substituting array accesses."""
        if (
            node.is_constant()
            or node.is_variable_exp()
            or node.is_timing_exp()
            or node.is_parameter_exp()
        ):
            return node
        if node.is_fluent_exp():
            return self._transform_fluent_exp(old_problem, new_problem, node)
        if node.is_forall() or node.is_exists():
            return self._transform_quantifier(old_problem, new_problem, node)
        if node.is_array_access():
            return self._transform_array_access(old_problem, new_problem, node)
        # Special case: array fluent comparisons
        if (node.is_equals() or node.is_iff()) and node.arg(0).type.is_array_type():
            return self._transform_array_comparison(old_problem, new_problem, node)

        # Generic recursive transformation
        em = old_problem.environment.expression_manager
        new_args = [
            self._transform_expression(old_problem, new_problem, arg)
            for arg in node.args
        ]
        defined_args = self._handle_none_args(node.node_type, new_args)
        if defined_args is None or not defined_args:
            return None
        return em.create_node(node.node_type, tuple(defined_args)).simplify()

    # ==================== ACTION TRANSFORMATION ====================

    def _add_effect_to_action(
        self,
        action: InstantaneousAction,
        effect_type: str,
        fluent: FNode,
        value: FNode,
        condition: FNode,
        forall: Tuple,
    ):
        """Add effect to action based on type."""
        if effect_type == "increase":
            action.add_increase_effect(fluent, value, condition, forall)
        elif effect_type == "decrease":
            action.add_decrease_effect(fluent, value, condition, forall)
        else:
            action.add_effect(fluent, value, condition, forall)

    def _add_single_effect(
        self,
        action: InstantaneousAction,
        effect_type: str,
        fluent: Optional[FNode],
        value: Optional[FNode],
        condition: Optional[FNode],
        forall: Tuple,
    ) -> bool:
        """Add single effect to action. Returns False if action should be pruned."""
        if condition is None or condition.is_false():
            return True  # This effect never fires.
        if fluent is None or value is None:
            # The assignment is invalid only when its condition holds. Remove
            # the effect and prevent it from firing, as in IPAVR.
            em = action.environment.expression_manager
            guard = em.Not(condition)
            if forall:
                guard = em.Forall(guard, *forall)
            guard = guard.simplify()
            if guard.is_false():
                return False
            if not guard.is_true():
                action.add_precondition(guard)
            return True
        self._add_effect_to_action(
            action, effect_type, fluent, value, condition, forall
        )
        return True

    def _add_instantiated_effect(
        self,
        problem: Problem,
        new_problem: Problem,
        effect: Effect,
        new_action: InstantaneousAction,
    ) -> bool:
        """Add single effect to action. Returns False if action should be pruned."""
        # A universal effect over an empty object domain has no instances.
        if any(
            variable.type.is_user_type() and not any(problem.objects(variable.type))
            for variable in effect.forall
        ):
            return True
        # Determine effect type
        if effect.is_increase():
            effect_type = "increase"
        elif effect.is_decrease():
            effect_type = "decrease"
        else:
            effect_type = "none"

        new_condition = self._transform_expression(
            problem, new_problem, effect.condition
        )
        if new_condition is None or new_condition.is_false():
            return True
        if effect.fluent.type.is_array_type():
            target = self._expand_array_expression(problem, new_problem, effect.fluent)
            source = self._expand_array_expression(problem, new_problem, effect.value)
            if (
                target is None
                or source is None
                or target[1] != source[1]
                or target[0].keys() != source[0].keys()
            ):
                return self._add_single_effect(
                    new_action, effect_type, None, None, new_condition, effect.forall
                )
            for position, fluent in target[0].items():
                self._add_effect_to_action(
                    new_action,
                    effect_type,
                    fluent,
                    source[0][position],
                    new_condition,
                    effect.forall,
                )
            return True

        new_fluent = self._transform_expression(problem, new_problem, effect.fluent)
        new_value = self._transform_expression(problem, new_problem, effect.value)

        return self._add_single_effect(
            new_action,
            effect_type,
            new_fluent,
            new_value,
            new_condition,
            effect.forall,
        )

    def _add_instantiated_effects(
        self,
        problem: Problem,
        new_problem: Problem,
        old_action: InstantaneousAction,
        new_action: InstantaneousAction,
    ) -> bool:
        """Add effects, returning False only when the action is inapplicable."""
        for effect in old_action.effects:
            success = self._add_instantiated_effect(
                problem, new_problem, effect, new_action
            )
            if not success:
                return False

        return True  # A valid array assignment may have no defined positions.

    def _transform_action_arrays(
        self, problem: Problem, new_problem: Problem, old_action: InstantaneousAction
    ) -> Union[Action, None]:
        """Transform array accesses in action."""
        params = OrderedDict((p.name, p.type) for p in old_action.parameters)
        new_action = InstantaneousAction(
            old_action.name, _parameters=params, _env=problem.environment
        )

        # Transform preconditions
        for precondition in old_action.preconditions:
            new_precondition = self._transform_expression(
                problem, new_problem, precondition
            )

            if new_precondition is None or new_precondition == FALSE():
                return None  # Impossible action

            new_action.add_precondition(new_precondition)

        # Transform effects
        has_valid_effects = self._add_instantiated_effects(
            problem, new_problem, old_action, new_action
        )

        if not has_valid_effects:
            return None

        return new_action

    def _transform_actions(
        self, problem: Problem, new_problem: Problem
    ) -> Dict[Action, Optional[Action]]:
        """Transform all actions by substituting array accesses."""
        new_to_old: Dict[Action, Optional[Action]] = {}
        for action in problem.actions:
            assert isinstance(action, InstantaneousAction), (
                "ArrayFluentsRemover supports only instantaneous actions."
            )
            new_action = self._transform_action_arrays(problem, new_problem, action)
            if new_action is not None:
                new_problem.add_action(new_action)
                new_to_old[new_action] = action
        return new_to_old

    # ==================== FLUENT TRANSFORMATION ====================

    def _get_undefined_positions(
        self, problem: Problem, fluent: Fluent
    ) -> Set[Tuple[int, ...]]:
        """
        Returns the undefined positions of an array fluent, those holding None in its initial value.
        They are fixed by the whole value of each state variable (explicit value or default value),
        and must be the same for all of them. A position undefined in the default cannot be given a value.
        """

        def nones(value: FNode, prefix: Tuple[int, ...]) -> Set[Tuple[int, ...]]:
            result = set()
            for i, element in enumerate(value.array_constant_value()):
                if element is None:
                    result.add(prefix + (i,))
                elif element.is_array_constant():
                    result |= nones(element, prefix + (i,))
            return result

        # The same undefined positions in the whole value of every state variable
        undefined: Optional[Set[Tuple[int, ...]]] = None
        first = None
        for f_exp in get_all_fluent_exp(problem, fluent):
            value = problem.initial_value(f_exp)
            current = (
                nones(value, ())
                if value is not None and value.is_array_constant()
                else set()
            )
            if undefined is None:
                undefined, first = current, f_exp
            elif current != undefined:
                raise UPProblemDefinitionError(
                    f"All the state variables of the array fluent {fluent.name} must have "
                    f"the same undefined positions in the initial state, but {first} and "
                    f"{f_exp} do not."
                )
        undefined = undefined or set()

        # A position undefined in the default cannot be given a value
        default = problem.fluents_defaults.get(fluent)
        if default is not None and not nones(default, ()) <= undefined:
            raise UPProblemDefinitionError(
                f"The initial value of {first} gives a value to a position that is "
                f"undefined in the default initial value of {fluent.name}."
            )

        # An explicit value of a cell or a row cannot change them
        for f, v in problem.explicit_initial_values.items():
            if not f.is_array_access():
                continue
            base, indices = self._unpack_array_access(f)
            if base.fluent() != fluent:
                continue
            prefix = tuple(indices)
            inside = {pos for pos in undefined if pos[: len(prefix)] == prefix}
            given = nones(v, prefix) if v.is_array_constant() else set()
            if any(prefix[: len(pos)] == pos for pos in undefined) or given != inside:
                raise UPProblemDefinitionError(
                    f"The initial value {f} := {v} changes the undefined positions of "
                    f"{fluent.name}, which are fixed by the value of the whole array."
                )

        # TEMPORARY: until the models use None, also honour Fluent.undefined_positions
        undefined |= set(fluent.undefined_positions or ())
        return undefined

    def _get_array_domain_and_type(self, fluent: Fluent) -> Tuple[List[int], Type]:
        """Extract domain and element type from array fluent."""
        current_type = fluent.type
        domain_ranges = []
        dimensions = []

        while current_type.is_array_type():
            assert isinstance(current_type, _ArrayType)
            dimensions.append(current_type.size)
            domain_ranges.append(range(current_type.size))
            current_type = current_type.elements_type

        # All possible positions
        all_positions = list(product(*domain_ranges))

        # Filter out undefined positions
        undefined = self.undefined_positions[fluent.name]
        valid_positions = [
            pos
            for pos in all_positions
            if not any(pos[: len(hole)] == hole for hole in undefined)
        ]
        self.domains[fluent.name] = valid_positions
        return dimensions, current_type

    def _get_element_value(self, array_value: FNode, indices: Tuple[int, ...]) -> FNode:
        """Extract element value from nested array constant."""
        element = array_value
        for idx in indices:
            element = element.array_constant_value()[idx]
        return element

    def _get_new_fluent_value(
        self, new_problem: Problem, new_fluent: Fluent, f: FNode, v: FNode
    ) -> Dict[FNode, FNode]:
        """Convert an array assignment to the corresponding indexed-fluent assignments."""
        # Extract pre-indices from fluent name
        base, pre_indices = self._unpack_array_access(f)
        old_params = list(base.args)
        new_equalities = {}

        if not f.type.is_array_type():
            # Single element: grid(P)[0][1] := value
            if tuple(pre_indices) not in self.domains[new_fluent.name]:
                self._undefined_access(f)  # strict: raises; permissive: returns None
            else:
                index_objs = [
                    self._get_index_object(new_problem, i) for i in pre_indices
                ]
                new_equalities[new_fluent(*(index_objs + old_params))] = v
        else:
            # Full or partial array: expand over the positions
            # pre_indices are the already-fixed dimensions (empty for a full array).
            pre = tuple(pre_indices)
            post_indices = [
                pos[len(pre) :]
                for pos in self.domains[new_fluent.name]
                if pos[: len(pre)] == pre
            ]
            for post_idx in post_indices:
                full_idx = list(pre) + list(post_idx)
                index_objs = [self._get_index_object(new_problem, i) for i in full_idx]
                element_value = self._get_element_value(v, post_idx)
                new_equalities[new_fluent(*(index_objs + old_params))] = element_value

        return new_equalities

    def _unpack_array_access(self, node):
        """
        Given a (possibly nested) ARRAY_ACCESS node, return:
        - the base FluentExp (e.g. grid(B))
        - the list of index values (ints), outermost-last

        E.g. grid(B)[1][6] -> (grid(B), [1, 6])
        """
        indices = []
        while node.is_array_access():
            idx = node.arg(1).simplify()
            assert idx.is_int_constant(), f"Array index is not constant: {node.arg(1)}"
            indices.append(idx.constant_value())
            node = node.arg(0)
        indices.reverse()  # we collected outermost-first; reverse to get [row, col]
        return node, indices  # node is now the base FluentExp, e.g. grid(B)

    def _add_array_as_indexed_fluent(
        self, problem, new_problem, fluent, default_value, index_ut
    ):
        """Transform array fluent into indexed fluent."""
        # Get domain and element type
        n_elements, element_type = self._get_array_domain_and_type(fluent)
        max_index = max(n_elements)

        # Add index objects (with cache)
        for i in range(max_index):
            self._get_index_object(new_problem, i)

        # Create new signature with Index parameters
        new_signature = [
            Parameter(f"i_{dim + 1}", index_ut) for dim in range(len(n_elements))
        ] + list(fluent.signature)

        new_fluent = Fluent(
            fluent.name, element_type, new_signature, fluent.environment
        )
        # The default is a whole array, used by the state variables with no explicit value. If it holds the same
        # value at every position, that value is the default of the new fluent. Otherwise, each of those state
        # variables gets the default array as its initial value.
        uses_default = []
        if default_value is not None:
            uses_default = [
                f_exp
                for f_exp in get_all_fluent_exp(problem, fluent)
                if f_exp not in problem.explicit_initial_values
            ]
        default_values = {
            self._get_element_value(default_value, pos)
            for pos in self.domains[fluent.name]
            if uses_default
        }
        if len(default_values) == 1:
            (element_default,) = default_values
            new_problem.add_fluent(new_fluent, default_initial_value=element_default)
        else:
            new_problem.add_fluent(new_fluent)
            for f_exp in uses_default:
                for nf, nv in self._get_new_fluent_value(
                    new_problem, new_fluent, f_exp, default_value
                ).items():
                    new_problem.set_initial_value(nf, nv)

        # Set initial values
        for f, v in problem.explicit_initial_values.items():
            base = f
            while base.is_array_access():
                base = base.arg(0)
            if base.fluent() == fluent:
                new_equalities = self._get_new_fluent_value(
                    new_problem, new_fluent, f, v
                )
                for nf, nv in new_equalities.items():
                    new_problem.set_initial_value(nf, nv)

    def _transform_fluents(self, problem: Problem, new_problem: Problem):
        """Transform array fluents to indexed fluents."""
        index_ut = UserType("Index")

        for fluent in problem.fluents:
            default_value = problem.fluents_defaults.get(fluent)

            if fluent.type.is_array_type():
                self.undefined_positions[fluent.name] = self._get_undefined_positions(
                    problem, fluent
                )
                self._add_array_as_indexed_fluent(
                    problem, new_problem, fluent, default_value, index_ut
                )
            else:
                new_problem.add_fluent(fluent, default_initial_value=default_value)
                for f, v in problem.explicit_initial_values.items():
                    base = f
                    while base.is_array_access():
                        base = base.arg(0)
                    if base.fluent() == fluent:
                        new_problem.set_initial_value(fluent(*f.args), v)

    # ==================== AXIOMS TRANSFORMATION ====================

    def _transform_axioms(
        self, problem: Problem, new_problem: Problem, new_to_old: Dict
    ):
        """
        Transform axioms. An axiom whose body is undefined is dropped, and if all the axioms of a derived fluent
        are dropped, the fluent is undefined wherever it is used.
        """
        for axiom in problem.axioms:
            # Check for integer parameters
            for param in axiom.parameters:
                if param.type.is_int_type():
                    raise NotImplementedError(
                        "Integer parameters in axioms are not supported!"
                    )
        heads = {axiom.head.fluent.fluent() for axiom in problem.axioms}
        # Repeat while new derived fluents become undefined, since they can occur in other bodies
        while True:
            kept = []
            for axiom in problem.axioms:
                bodies = [
                    self._transform_expression(problem, new_problem, body)
                    for body in axiom.body
                ]
                if None not in bodies:
                    kept.append((axiom, bodies))
            undefined = heads - {axiom.head.fluent.fluent() for axiom, _ in kept}
            if undefined == self._undefined_derived:
                break
            self._undefined_derived = undefined

        for axiom, bodies in kept:
            params = OrderedDict((p.name, p.type) for p in axiom.parameters)
            new_axiom_name = get_fresh_name(new_problem, axiom.name)
            new_axiom = Axiom(new_axiom_name, params, axiom.environment)
            new_axiom.set_head(axiom.head.fluent)
            for body in bodies:
                new_axiom.add_body_condition(body)
            new_problem.add_axiom(new_axiom)
            new_to_old[new_axiom] = axiom

    # ==================== GOAL TRANSFORMATION ====================

    def _transform_goals(self, problem: Problem, new_problem: Problem):
        """Transform all goals."""
        for goal in problem.goals:
            new_goal = self._transform_expression(problem, new_problem, goal)
            if new_goal is None:
                # An undefined goal cannot be satisfied: the problem becomes unsolvable
                new_goal = FALSE()
            new_problem.add_goal(new_goal)

    # ==================== MAIN COMPILATION ====================

    def _compile(
        self,
        problem: "up.model.AbstractProblem",
        compilation_kind: "up.engines.CompilationKind",
    ) -> CompilerResult:
        """Main compilation method."""
        assert isinstance(problem, Problem)
        self.domains.clear()
        self.undefined_positions.clear()
        self._index_objects_cache.clear()

        # Create new problem
        if type(problem) is Problem:
            new_problem = Problem(problem.name, problem.environment)
            problem._clone_to_without_actions_and_metrics(new_problem)
        else:
            new_problem = problem.clone()
            new_problem.clear_actions()
            new_problem.clear_quality_metrics()
        new_problem.name = f"{self.name}_{problem.name}"
        new_problem.clear_fluents()
        new_problem.clear_goals()
        new_problem.clear_axioms()
        new_problem.explicit_initial_values.clear()
        assert self.mode == "strict" or self.mode == "permissive"

        # Transform components. Axioms go first, so that actions and goals know which derived fluents are undefined
        self._transform_fluents(problem, new_problem)
        self._undefined_derived = set()
        axioms_new_to_old = {}
        self._transform_axioms(problem, new_problem, axioms_new_to_old)
        new_to_old = self._transform_actions(problem, new_problem)
        self._transform_goals(problem, new_problem)
        new_to_old.update(axioms_new_to_old)

        # Transform quality metrics
        for metric in problem.quality_metrics:
            if metric.is_minimize_action_costs():
                new_problem.add_quality_metric(
                    updated_minimize_action_costs(
                        metric, new_to_old, new_problem.environment
                    )
                )
            else:
                new_problem.add_quality_metric(metric)

        return CompilerResult(
            new_problem, partial(replace_action, map=new_to_old), self.name
        )
