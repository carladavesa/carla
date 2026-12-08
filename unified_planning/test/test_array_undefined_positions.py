# Copyright 2026 Unified Planning library and its maintainers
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

from unified_planning.shortcuts import *
from unified_planning.exceptions import (
    UPExpressionDefinitionError,
    UPProblemDefinitionError,
    UPTypeError,
)
from unified_planning.engines import CompilationKind
from unified_planning.test import unittest_TestCase

# A 2x2 grid with a wall at position (0, 0)
WALL = [[None, False], [False, False]]


class TestArrayUndefinedPositions(unittest_TestCase):
    def setUp(self):
        super().setUp()
        self.P = UserType("P")
        self.p1 = Object("p1", self.P)
        self.p2 = Object("p2", self.P)
        self.em = get_environment().expression_manager

    def grid_problem(self, default):
        """A problem with an array fluent g(p) of 2x2 Booleans and the given default."""
        problem = Problem("grid")
        problem.add_objects([self.p1, self.p2])
        g = Fluent("g", ArrayType(2, ArrayType(2, BoolType())), p=self.P)
        problem.add_fluent(g, default_initial_value=default)
        a = InstantaneousAction("a")
        a.add_precondition(g(self.p1)[1][1])
        a.add_effect(g(self.p1)[0][1], True)
        problem.add_action(a)
        problem.add_goal(g(self.p1)[0][1])
        return problem, g

    def compile(self, problem, mode="permissive"):
        with Compiler(
            problem_kind=problem.kind,
            compilation_kind=CompilationKind.ARRAY_FLUENTS_REMOVING,
            params={"mode": mode},
        ) as compiler:
            return compiler.compile(problem).problem

    def test_array_constant_with_undefined_positions(self):
        problem = Problem("p")
        a = Fluent("a", ArrayType(3, IntType(0, 5)))
        problem.add_fluent(a, default_initial_value=0)
        problem.set_initial_value(a, [None, 1, 2])
        value = problem.initial_value(a)
        self.assertEqual(str(value), "[⊥, 1, 2]")
        # The element type ignores the undefined positions
        self.assertEqual(value.type, ArrayType(3, IntType(1, 2)))
        # A whole row can be undefined
        b = Fluent("b", ArrayType(2, ArrayType(2, IntType(0, 5))))
        problem.add_fluent(b)
        problem.set_initial_value(b, [[1, 2], None])
        self.assertEqual(str(problem.initial_value(b)), "[[1, 2], ⊥]")
        # The element type cannot be inferred if every position is undefined
        with self.assertRaises(UPTypeError):
            problem.set_initial_value(a, [None, None, None])
        # The clone keeps the undefined positions
        self.assertEqual(problem.clone().initial_value(a), value)

    def test_undefined_positions_only_in_initial_values(self):
        problem = Problem("p")
        a = Fluent("a", ArrayType(3, IntType(0, 5)))
        b = Fluent("b", IntType(0, 5))
        problem.add_fluent(a, default_initial_value=0)
        problem.add_fluent(b, default_initial_value=0)
        action = InstantaneousAction("act")
        with self.assertRaises(UPExpressionDefinitionError):
            self.em.Array([None, 1])
        with self.assertRaises(UPExpressionDefinitionError):
            self.em.Array([[1, None]])
        with self.assertRaises(UPExpressionDefinitionError):
            action.add_precondition(Equals(a, [None, 1, 2]))
        with self.assertRaises(UPExpressionDefinitionError):
            problem.add_goal(Equals(a, [None, 1, 2]))
        with self.assertRaises(UPTypeError):
            action.add_effect(a, [None, 1, 2])
        # An undefined position is given inside the value of the whole array
        with self.assertRaises(UPExpressionDefinitionError):
            problem.set_initial_value(a[0], None)
        # A fluent that is not an array cannot be None, as in UP
        with self.assertRaises(UPTypeError):
            problem.set_initial_value(b, None)

    def test_array_default(self):
        problem, g = self.grid_problem(False)
        # A single element is copied to every position
        self.assertEqual(
            problem.fluents_defaults[g],
            self.em.Array([[False, False], [False, False]]),
        )
        # A whole array, possibly with undefined positions
        problem, g = self.grid_problem(WALL)
        self.assertEqual(
            str(problem.fluents_defaults[g]), "[[⊥, false], [false, false]]"
        )
        # A default that is already an FNode, as when a compiler copies a fluent
        other = Problem("other")
        other.add_fluent(
            Fluent("h", ArrayType(2, ArrayType(2, BoolType()))),
            default_initial_value=problem.fluents_defaults[g],
        )
        # The shape must match the type
        with self.assertRaises(UPTypeError):
            Problem("q").add_fluent(
                Fluent("h", ArrayType(2, ArrayType(2, BoolType()))),
                default_initial_value=[False, True],
            )

    def test_afr_default(self):
        # The same value at every position: it is the default of the new fluent
        problem, g = self.grid_problem(False)
        compiled = self.compile(problem)
        (new_g,) = compiled.fluents
        self.assertEqual(compiled.fluents_defaults[new_g], FALSE())
        # Different values: each state variable gets the default array, and the explicit values override it
        problem, g = self.grid_problem([[False, True], [True, False]])
        problem.set_initial_value(g(self.p1)[0][0], True)
        compiled = self.compile(problem)
        values = {
            str(f): v.bool_constant_value() for f, v in compiled.initial_values.items()
        }
        self.assertEqual(
            values,
            {
                "g(i0, i0, p1)": True,
                "g(i0, i1, p1)": True,
                "g(i1, i0, p1)": True,
                "g(i1, i1, p1)": False,
                "g(i0, i0, p2)": False,
                "g(i0, i1, p2)": True,
                "g(i1, i0, p2)": True,
                "g(i1, i1, p2)": False,
            },
        )

    def test_afr_undefined_positions(self):
        def accepted(default, setup):
            problem, g = self.grid_problem(default)
            setup(problem, g)
            self.compile(problem)

        def rejected(default, setup):
            with self.assertRaises(UPProblemDefinitionError):
                accepted(default, setup)

        p1, p2 = self.p1, self.p2
        walls = [[False, True], [None, False]]
        # A cell elsewhere than the wall
        accepted(WALL, lambda pr, g: pr.set_initial_value(g(p1)[0][1], True))
        # A cell at the wall
        rejected(WALL, lambda pr, g: pr.set_initial_value(g(p1)[0][0], True))
        # Different undefined positions in the state variables
        rejected(
            WALL,
            lambda pr, g: pr.set_initial_value(g(p1), [[False, False], [False, False]]),
        )
        # The same undefined positions, but a value where the default is undefined
        rejected(
            WALL, lambda pr, g: [pr.set_initial_value(g(p), walls) for p in (p1, p2)]
        )
        # A row that adds an undefined position
        rejected(WALL, lambda pr, g: pr.set_initial_value(g(p1)[1], [None, False]))
        # A row that keeps the undefined position
        accepted(WALL, lambda pr, g: pr.set_initial_value(g(p2)[0], [None, True]))
        # A whole row undefined
        accepted([[False, False], None], lambda pr, g: None)
        # A default with no undefined positions and whole values with walls
        accepted(
            False, lambda pr, g: [pr.set_initial_value(g(p), walls) for p in (p1, p2)]
        )

    def test_afr_access_to_undefined_position(self):
        problem, g = self.grid_problem(WALL)
        b = InstantaneousAction("b")
        b.add_precondition(g(self.p1)[0][0])
        b.add_effect(g(self.p1)[1][0], True)
        problem.add_action(b)
        # strict: an error
        with self.assertRaises(UPProblemDefinitionError):
            self.compile(problem, "strict")
        # permissive: the precondition is undefined, so the action is dropped
        compiled = self.compile(problem, "permissive")
        self.assertEqual([a.name for a in compiled.actions], ["a"])

    def test_constants_with_non_constant_elements(self):
        T = UserType("T")
        o = Object("o", T)
        action = InstantaneousAction("act", x=T, n=IntType(0, 1))
        x, n = action.parameter("x"), action.parameter("n")
        f = Fluent("f", ArrayType(2, IntType(0, 3)))
        # The elements of array and set constants must be constants
        with self.assertRaises(UPExpressionDefinitionError):
            self.em.Array([n, 1])
        with self.assertRaises(UPExpressionDefinitionError):
            self.em.Array([f[0], 1])
        with self.assertRaises(UPExpressionDefinitionError):
            self.em.Set({x})
        # Adding a non-constant element to the empty set is not a constant
        self.assertTrue(self.em.SetAdd(self.em.EMPTY_SET(), x).is_set_add())
        self.assertEqual(self.em.SetAdd(self.em.EMPTY_SET(), x).type, SetType(T))
        self.assertEqual(self.em.SetAdd(self.em.EMPTY_SET(), o), self.em.Set({o}))

    def test_type_checking(self):
        a = Fluent("a", ArrayType(3, IntType(0, 5)))
        b = Fluent("b", BoolType())
        T, U = UserType("T"), UserType("U")
        o, u = Object("o", T), Object("u", U)
        action = InstantaneousAction("act", r=IntType(0, 2))
        r = action.parameter("r")
        # The index of an array access must be an integer
        self.assertEqual(a[r].type, IntType(0, 5))
        with self.assertRaises(UPTypeError):
            _ = a[b].type
        # Arrays compared with Equals must have the same size
        self.assertEqual(Equals(a, [1, 2, 3]).type, BoolType())
        with self.assertRaises(UPTypeError):
            _ = Equals(a, [1, 2]).type
        # The elements of an array constant must have a common type
        for elements in ([o, 1], [True, o], [o, u], [[1, 2, 3], [1, 2]]):
            with self.assertRaises(UPTypeError):
                _ = self.em.Array(elements).type