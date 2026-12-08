from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from typing import Dict, List, Sequence, Tuple


ELEMENT_SYMBOLS = frozenset(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu "
    "Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs "
    "Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl "
    "Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh "
    "Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
)
OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}"}
CLOSE_TO_OPEN = {closing: opening for opening, closing in OPEN_TO_CLOSE.items()}
ARROW_PATTERN = re.compile(r"<=>|⇌|->|→|=")
PHASE_PATTERN = re.compile(r"\((?:aq|s|l|g)\)$", re.IGNORECASE)
CARET_CHARGE_PATTERN = re.compile(r"\^(\d*)([+-])$")


class ChemistryInputError(ValueError):
    """Raised when an equation or formula is outside the supported notation."""


@dataclass(frozen=True)
class Species:
    formula: str
    atoms: Dict[str, int]
    charge: int
    coefficient: int
    phase: str = ""


@dataclass(frozen=True)
class BalanceResult:
    original_equation: str
    balanced_equation: str
    coefficients: Tuple[int, ...]
    atom_counts: Dict[str, Tuple[int, int]]
    charge_counts: Tuple[int, int]
    conservation_equations: Tuple[str, ...]
    explanation: Tuple[str, ...]


def _read_number(text: str, index: int) -> Tuple[int, int]:
    end = index
    while end < len(text) and text[end].isdigit():
        end += 1
    if end == index:
        return 1, index
    value = int(text[index:end])
    if value < 1:
        raise ChemistryInputError("Formula multipliers must be positive integers.")
    return value, end


def _add_atoms(target: Dict[str, int], source: Dict[str, int], multiplier: int) -> None:
    for symbol, count in source.items():
        target[symbol] = target.get(symbol, 0) + count * multiplier


def _parse_formula_segment(segment: str) -> Dict[str, int]:
    leading_multiplier, index = _read_number(segment, 0)
    if index == len(segment):
        raise ChemistryInputError("A hydrate multiplier must be followed by a formula.")

    groups: List[Tuple[str, Dict[str, int]]] = [("", {})]
    while index < len(segment):
        char = segment[index]
        if char in OPEN_TO_CLOSE:
            groups.append((char, {}))
            index += 1
            continue

        if char in CLOSE_TO_OPEN:
            if len(groups) == 1 or groups[-1][0] != CLOSE_TO_OPEN[char]:
                raise ChemistryInputError("Check the brackets in the chemical formula.")
            _, group = groups.pop()
            if not group:
                raise ChemistryInputError("Empty brackets are not valid in a formula.")
            multiplier, index = _read_number(segment, index + 1)
            _add_atoms(groups[-1][1], group, multiplier)
            continue

        if char.isupper():
            end = index + 1
            while end < len(segment) and segment[end].islower():
                end += 1
            symbol = segment[index:end]
            if symbol not in ELEMENT_SYMBOLS:
                raise ChemistryInputError(f"Unknown element symbol: {symbol}.")
            count, index = _read_number(segment, end)
            atom_counts = groups[-1][1]
            atom_counts[symbol] = atom_counts.get(symbol, 0) + count
            continue

        if char.islower():
            raise ChemistryInputError("Element symbols must start with an uppercase letter.")
        raise ChemistryInputError(f"Unsupported character {char!r} in formula {segment!r}.")

    if len(groups) != 1:
        raise ChemistryInputError("A closing bracket is missing from the chemical formula.")

    result: Dict[str, int] = {}
    _add_atoms(result, groups[0][1], leading_multiplier)
    return result


def parse_formula(formula: str) -> Tuple[Dict[str, int], int, str]:
    """Parse a chemical formula, returning atom counts, charge, and phase."""
    text = formula.strip().replace(" ", "")
    if not text:
        raise ChemistryInputError("Enter a chemical formula.")

    phase = ""
    phase_match = PHASE_PATTERN.search(text)
    if phase_match:
        phase = text[phase_match.start() :]
        text = text[: phase_match.start()]

    charge = 0
    charge_match = CARET_CHARGE_PATTERN.search(text)
    if charge_match:
        magnitude = int(charge_match.group(1) or "1")
        charge = magnitude if charge_match.group(2) == "+" else -magnitude
        text = text[: charge_match.start()]
    elif text.endswith(("+", "-")):
        raise ChemistryInputError(
            "Write ionic charges with a caret, for example Na^+, SO4^2- or Fe^3+."
        )

    if text == "e" and charge == -1:
        return {}, charge, phase
    if not text:
        raise ChemistryInputError("A charge must follow a chemical formula.")

    atoms: Dict[str, int] = {}
    for segment in re.split(r"[.·]", text):
        if not segment:
            raise ChemistryInputError("Check the hydrate separator in the formula.")
        _add_atoms(atoms, _parse_formula_segment(segment), 1)
    return atoms, charge, phase


def _parse_species(term: str) -> Species:
    text = term.strip()
    coefficient = 1
    match = re.match(r"^(\d+)\s*(?=[A-Z\[\({])", text)
    if match:
        coefficient = int(match.group(1))
        if coefficient < 1:
            raise ChemistryInputError("Equation coefficients must be positive integers.")
        text = text[match.end() :].strip()

    atoms, charge, phase = parse_formula(text)
    return Species(
        formula=text[: -len(phase)] if phase else text,
        atoms=atoms,
        charge=charge,
        coefficient=coefficient,
        phase=phase,
    )


def parse_equation(equation: str) -> Tuple[List[Species], List[Species]]:
    text = equation.strip()
    arrows = list(ARROW_PATTERN.finditer(text))
    if len(arrows) != 1:
        raise ChemistryInputError("Enter one reaction arrow, such as Mg + O2 -> MgO.")

    arrow = arrows[0]
    left_text, right_text = text[: arrow.start()].strip(), text[arrow.end() :].strip()
    if not left_text or not right_text:
        raise ChemistryInputError("Enter at least one reactant and one product.")

    def split_side(side: str) -> List[Species]:
        terms = re.split(r"\s+\+\s+", side)
        if any(not term.strip() for term in terms):
            raise ChemistryInputError("Separate compounds with a plus sign.")
        if len(terms) == 1 and "+" in side and "^" not in side:
            raise ChemistryInputError(
                "Put spaces around compound separators, for example Mg + O2 -> MgO."
            )
        return [_parse_species(term) for term in terms]

    left, right = split_side(left_text), split_side(right_text)
    if not left or not right:
        raise ChemistryInputError("Enter at least one reactant and one product.")
    return left, right


def parse_reactants(reactants: str) -> Tuple[Species, ...]:
    """Parse a plus-separated reactant list without inferring any products."""
    text = reactants.strip()
    if not text:
        raise ChemistryInputError("Enter the reactants whose products you want to predict.")
    if ARROW_PATTERN.search(text):
        raise ChemistryInputError("Enter reactants only; do not include an arrow or products.")

    terms = re.split(r"\s+\+\s+", text)
    if any(not term.strip() for term in terms):
        raise ChemistryInputError("Separate reactants with a plus sign.")
    if len(terms) == 1 and "+" in text and "^" not in text:
        raise ChemistryInputError(
            "Put spaces around reactant separators, for example Na + H2O."
        )
    return tuple(_parse_species(term) for term in terms)


def _reactant_fingerprint(species: Sequence[Species]) -> frozenset:
    return frozenset(
        (tuple(sorted(item.atoms.items())), item.charge)
        for item in species
    )


def reaction_matches_reactants(reactants: str, equation: str) -> bool:
    """Check whether a curated reaction has the same reactants, in any order."""
    input_species = parse_reactants(reactants)
    reaction_left, _ = parse_equation(equation)
    return _reactant_fingerprint(input_species) == _reactant_fingerprint(reaction_left)


def _rref(matrix: Sequence[Sequence[Fraction]]) -> Tuple[List[List[Fraction]], List[int]]:
    rows = [list(row) for row in matrix]
    if not rows:
        return rows, []

    pivot_columns: List[int] = []
    pivot_row = 0
    column_count = len(rows[0])
    for column in range(column_count):
        candidate = next(
            (row for row in range(pivot_row, len(rows)) if rows[row][column]),
            None,
        )
        if candidate is None:
            continue
        rows[pivot_row], rows[candidate] = rows[candidate], rows[pivot_row]
        pivot = rows[pivot_row][column]
        rows[pivot_row] = [value / pivot for value in rows[pivot_row]]
        for row in range(len(rows)):
            if row == pivot_row or not rows[row][column]:
                continue
            factor = rows[row][column]
            rows[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(rows[row], rows[pivot_row])
            ]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == len(rows):
            break
    return rows, pivot_columns


def _format_linear_sum(values: Sequence[int], labels: Sequence[str]) -> str:
    parts = []
    for value, label in zip(values, labels):
        if value:
            parts.append(f"{'' if value == 1 else value}{label}")
    return " + ".join(parts) or "0"


def _build_conservation_equations(
    species: Sequence[Species], left_count: int
) -> Tuple[str, ...]:
    labels = [f"c{index + 1}" for index in range(len(species))]
    equations: List[str] = []
    elements = sorted({symbol for item in species for symbol in item.atoms})
    for element in elements:
        left_values = [item.atoms.get(element, 0) for item in species[:left_count]]
        right_values = [item.atoms.get(element, 0) for item in species[left_count:]]
        if any(left_values) or any(right_values):
            equations.append(
                f"{element}: {_format_linear_sum(left_values, labels[:left_count])} = "
                f"{_format_linear_sum(right_values, labels[left_count:])}"
            )
    if any(item.charge for item in species):
        left_values = [item.charge for item in species[:left_count]]
        right_values = [item.charge for item in species[left_count:]]
        equations.append(
            f"Charge: {_format_linear_sum(left_values, labels[:left_count])} = "
            f"{_format_linear_sum(right_values, labels[left_count:])}"
        )
    return tuple(equations)


def _smallest_integer_null_vector(matrix: Sequence[Sequence[int]]) -> Tuple[int, ...]:
    rref, pivot_columns = _rref(
        [[Fraction(value) for value in row] for row in matrix]
    )
    column_count = len(matrix[0])
    free_columns = [column for column in range(column_count) if column not in pivot_columns]
    if not free_columns:
        raise ChemistryInputError("No non-zero coefficient set balances this equation.")
    if len(free_columns) != 1:
        raise ChemistryInputError(
            "This equation has multiple possible coefficient sets. Add the intended "
            "products or simplify it to one reaction."
        )

    solution = [Fraction(0) for _ in range(column_count)]
    solution[free_columns[0]] = Fraction(1)
    for row_index in range(len(pivot_columns) - 1, -1, -1):
        pivot = pivot_columns[row_index]
        solution[pivot] = -sum(
            rref[row_index][column] * solution[column]
            for column in free_columns
        )

    if any(value == 0 for value in solution):
        raise ChemistryInputError(
            "The equation requires a zero coefficient and cannot be balanced as entered."
        )
    if all(value < 0 for value in solution):
        solution = [-value for value in solution]
    if any(value < 0 for value in solution):
        raise ChemistryInputError(
            "No positive coefficients balance the compounds as entered."
        )

    denominator_lcm = math.lcm(*(value.denominator for value in solution))
    integers = [int(value * denominator_lcm) for value in solution]
    divisor = reduce(math.gcd, integers)
    integers = [value // divisor for value in integers]
    return tuple(integers)


def balance_equation(equation: str) -> BalanceResult:
    left, right = parse_equation(equation)
    species = left + right
    elements = sorted({symbol for item in species for symbol in item.atoms})
    matrix: List[List[int]] = []
    for element in elements:
        matrix.append(
            [item.atoms.get(element, 0) for item in left]
            + [-item.atoms.get(element, 0) for item in right]
        )
    if any(item.charge for item in species):
        matrix.append([item.charge for item in left] + [-item.charge for item in right])

    if not matrix or not any(any(row) for row in matrix):
        raise ChemistryInputError("The equation does not contain balanceable compounds.")

    coefficients = _smallest_integer_null_vector(matrix)
    left_count = len(left)
    counts: Dict[str, Tuple[int, int]] = {}
    for element in elements:
        left_total = sum(
            coefficients[index] * item.atoms.get(element, 0)
            for index, item in enumerate(left)
        )
        right_total = sum(
            coefficients[left_count + index] * item.atoms.get(element, 0)
            for index, item in enumerate(right)
        )
        counts[element] = (left_total, right_total)

    left_charge = sum(
        coefficient * item.charge
        for coefficient, item in zip(coefficients[:left_count], left)
    )
    right_charge = sum(
        coefficient * item.charge
        for coefficient, item in zip(coefficients[left_count:], right)
    )
    if any(left_total != right_total for left_total, right_total in counts.values()):
        raise ChemistryInputError("The generated coefficients did not conserve atoms.")
    if left_charge != right_charge:
        raise ChemistryInputError("The generated coefficients did not conserve charge.")

    def format_side(items: Sequence[Species], values: Sequence[int]) -> str:
        formatted = []
        for item, coefficient in zip(items, values):
            compound = f"{item.formula}{item.phase}"
            formatted.append(f"{'' if coefficient == 1 else coefficient}{compound}")
        return " + ".join(formatted)

    balanced = (
        f"{format_side(left, coefficients[:left_count])} → "
        f"{format_side(right, coefficients[left_count:])}"
    )
    explanation = (
        "The solver writes conservation equations for each element (and total charge "
        "when ions are present).",
        "It finds the smallest positive whole-number coefficients that satisfy those "
        "equations.",
        "The atom and charge totals shown below verify the result.",
    )
    return BalanceResult(
        original_equation=equation,
        balanced_equation=balanced,
        coefficients=coefficients,
        atom_counts=counts,
        charge_counts=(left_charge, right_charge),
        conservation_equations=_build_conservation_equations(species, left_count),
        explanation=explanation,
    )


def equation_is_balanced(equation: str) -> bool:
    left, right = parse_equation(equation)
    left_counts: Dict[str, int] = {}
    right_counts: Dict[str, int] = {}
    for item in left:
        _add_atoms(left_counts, item.atoms, item.coefficient)
    for item in right:
        _add_atoms(right_counts, item.atoms, item.coefficient)
    if left_counts != right_counts:
        return False
    left_charge = sum(item.coefficient * item.charge for item in left)
    right_charge = sum(item.coefficient * item.charge for item in right)
    return left_charge == right_charge
