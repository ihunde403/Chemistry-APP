import unittest

from chemistry import (
    ChemistryInputError,
    balance_equation,
    equation_is_balanced,
    parse_formula,
    reaction_matches_reactants,
)


class FormulaParsingTests(unittest.TestCase):
    def test_parses_nested_groups_and_hydrates(self):
        atoms, charge, phase = parse_formula("CuSO4·5H2O(aq)")
        self.assertEqual(atoms, {"Cu": 1, "S": 1, "O": 9, "H": 10})
        self.assertEqual(charge, 0)
        self.assertEqual(phase, "(aq)")

    def test_parses_explicit_ion_charge(self):
        atoms, charge, _ = parse_formula("SO4^2-")
        self.assertEqual(atoms, {"S": 1, "O": 4})
        self.assertEqual(charge, -2)

    def test_rejects_mismatched_brackets(self):
        with self.assertRaisesRegex(ChemistryInputError, "brackets"):
            parse_formula("Mg(OH]")

    def test_rejects_empty_groups_and_zero_multipliers(self):
        for formula in ("Mg()2", "H0"):
            with self.subTest(formula=formula):
                with self.assertRaises(ChemistryInputError):
                    parse_formula(formula)


class EquationBalancingTests(unittest.TestCase):
    def test_balances_simple_oxidation(self):
        result = balance_equation("Mg + O2 -> MgO")
        self.assertEqual(result.balanced_equation, "2Mg + O2 → 2MgO")
        self.assertTrue(all(left == right for left, right in result.atom_counts.values()))

    def test_balances_combustion(self):
        result = balance_equation("C3H8 + O2 -> CO2 + H2O")
        self.assertEqual(result.balanced_equation, "C3H8 + 5O2 → 3CO2 + 4H2O")

    def test_preserves_phase_symbols(self):
        result = balance_equation("H2(g) + O2(g) -> H2O(l)")
        self.assertEqual(
            result.balanced_equation,
            "2H2(g) + O2(g) → 2H2O(l)",
        )

    def test_verifies_existing_coefficients(self):
        self.assertTrue(equation_is_balanced("2H2 + O2 -> 2H2O"))
        self.assertFalse(equation_is_balanced("H2 + O2 -> H2O"))

    def test_balances_ionic_redox_with_explicit_charge(self):
        result = balance_equation(
            "Fe^2+ + MnO4^- + H^+ -> Fe^3+ + Mn^2+ + H2O"
        )
        self.assertEqual(
            result.balanced_equation,
            "5Fe^2+ + MnO4^- + 8H^+ → 5Fe^3+ + Mn^2+ + 4H2O",
        )
        self.assertEqual(result.charge_counts[0], result.charge_counts[1])

    def test_balances_half_reaction_with_electrons(self):
        result = balance_equation(
            "MnO4^- + H^+ + e^- -> Mn^2+ + H2O"
        )
        self.assertEqual(
            result.balanced_equation,
            "MnO4^- + 8H^+ + 5e^- → Mn^2+ + 4H2O",
        )

    def test_rejects_ambiguous_products(self):
        with self.assertRaisesRegex(ChemistryInputError, "multiple possible"):
            balance_equation("C + O2 -> CO + CO2")

    def test_rejects_unknown_element_symbols(self):
        with self.assertRaisesRegex(ChemistryInputError, "Unknown element"):
            balance_equation("Xx2 + O2 -> XxO")


class ProductMatchingTests(unittest.TestCase):
    def test_matches_curated_reactants_in_any_order_and_ignores_coefficients(self):
        equation = "2Na(s) + 2H2O(l) -> 2NaOH(aq) + H2(g)"
        self.assertTrue(reaction_matches_reactants("H2O + Na", equation))
        self.assertTrue(reaction_matches_reactants("2Na(s) + 2H2O(l)", equation))

    def test_does_not_match_a_different_reactant_set(self):
        equation = "2Na(s) + 2H2O(l) -> 2NaOH(aq) + H2(g)"
        self.assertFalse(reaction_matches_reactants("Na + O2", equation))

    def test_requires_reactants_only_and_clear_separators(self):
        with self.assertRaisesRegex(ChemistryInputError, "reactants only"):
            reaction_matches_reactants(
                "Na + H2O -> NaOH",
                "Na + H2O -> NaOH + H2",
            )
        with self.assertRaisesRegex(ChemistryInputError, "spaces around"):
            reaction_matches_reactants(
                "Na+H2O",
                "2Na + 2H2O -> 2NaOH + H2",
            )


if __name__ == "__main__":
    unittest.main()
