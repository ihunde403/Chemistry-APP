import json
import tempfile
import unittest
from pathlib import Path

from chemistry import reaction_matches_reactants
from database import (
    DEFAULT_SEED,
    get_element,
    get_elements,
    get_notes,
    get_reactions,
    get_sources,
    initialize_database,
)


class ChemistryDatabaseTests(unittest.TestCase):
    def test_initializes_curated_records_and_source_links(self):
        seed = {
            "sources": [
                {
                    "source_id": "test-source",
                    "title": "Test chemistry reference",
                    "organization": "Test publisher",
                    "url": "https://example.org/chemistry",
                    "source_type": "textbook",
                }
            ],
            "elements": [
                {
                    "symbol": "Mg",
                    "atomic_number": 12,
                    "name": "Magnesium",
                    "group_number": 2,
                    "period": 3,
                    "block": "s",
                    "category": "alkaline earth metal",
                    "atomic_mass": "24.305",
                    "electron_configuration": "[Ne] 3s2",
                    "oxidation_states": [2],
                    "physical_state": "solid",
                    "appearance": "silvery-white",
                    "periodicity_note": "Test periodicity note.",
                    "everyday_uses": "Test application.",
                    "general_note": "",
                    "source_ids": ["test-source"],
                }
            ],
            "reactions": [
                {
                    "reaction_id": "mg-water",
                    "element_symbol": "Mg",
                    "category": "water",
                    "reagent": "water",
                    "concentration": "not specified",
                    "condition": "steam",
                    "equation": "Mg + H2O(g) → MgO + H2",
                    "explanation": "Test reaction.",
                    "observation": "",
                    "source_ids": ["test-source"],
                }
            ],
            "notes": [],
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            seed_path = root / "seed_data.json"
            database_path = root / "chemistry.sqlite"
            seed_path.write_text(json.dumps(seed), encoding="utf-8")
            initialize_database(database_path, seed_path)

            element = get_element("Mg", database_path)
            reactions = get_reactions("Mg", "water", database_path)
            sources = get_sources(element["source_ids"], database_path)

        self.assertEqual(element["name"], "Magnesium")
        self.assertEqual(element["oxidation_states"], [2])
        self.assertEqual(len(reactions), 1)
        self.assertEqual(reactions[0]["condition"], "steam")
        self.assertEqual(sources[0]["source_id"], "test-source")

    def test_rejects_unbalanced_seed_reactions(self):
        seed = {
            "sources": [],
            "elements": [],
            "reactions": [
                {
                    "reaction_id": "unbalanced",
                    "equation": "H2 + O2 -> H2O",
                }
            ],
            "notes": [],
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            seed_path = root / "seed_data.json"
            seed_path.write_text(json.dumps(seed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "is not balanced"):
                initialize_database(root / "chemistry.sqlite", seed_path)

    def test_rejects_unknown_source_references(self):
        seed = {
            "sources": [],
            "elements": [
                {
                    "symbol": "Mg",
                    "source_ids": ["missing-source"],
                }
            ],
            "reactions": [],
            "notes": [],
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            seed_path = root / "seed_data.json"
            seed_path.write_text(json.dumps(seed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown source"):
                initialize_database(root / "chemistry.sqlite", seed_path)

    def test_project_seed_covers_period_three_with_sourced_reactions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "chemistry.sqlite"
            initialize_database(database_path, DEFAULT_SEED)

            elements = get_elements(database_path)
            period_three = {
                item["symbol"] for item in elements if item["period"] == 3
            }
            reactions = get_reactions(database_path=database_path)
            reaction_elements = {item["element_symbol"] for item in reactions}
            notes = get_notes("Periodicity", database_path)
            halogens = {
                item["symbol"]
                for item in elements
                if item["group_number"] == 17
            }
            group_one_halide_reactions = [
                item
                for item in reactions
                if item["element_symbol"] in halogens
                and item["category"] == "alkali"
            ]
            chlorine_alkali_reactions = get_reactions(
                "Cl", "alkali", database_path
            )
            sodium_chlorine_matches = [
                item
                for item in reactions
                if reaction_matches_reactants("Na + Cl2", item["equation"])
            ]
            sodium_water_matches = [
                item
                for item in reactions
                if reaction_matches_reactants("H2O + Na", item["equation"])
            ]
            aluminum_alkali_matches = [
                item
                for item in reactions
                if reaction_matches_reactants(
                    "Al + NaOH + H2O", item["equation"]
                )
            ]
            unsupported_matches = [
                item
                for item in reactions
                if reaction_matches_reactants("Na + Ar", item["equation"])
            ]

        self.assertEqual(
            period_three,
            {"Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar"},
        )
        self.assertEqual(reaction_elements.intersection(period_three), period_three - {"Ar"})
        self.assertTrue(any(note["note_id"] == "period-3-periodicity" for note in notes))
        self.assertTrue(all(item["source_ids"] for item in reactions))
        self.assertEqual(
            {item["reaction_id"] for item in sodium_water_matches},
            {"sodium-water"},
        )
        self.assertEqual(
            {item["reaction_id"] for item in aluminum_alkali_matches},
            {"aluminum-strong-alkali"},
        )
        self.assertEqual(
            {item["reaction_id"] for item in chlorine_alkali_reactions},
            {"lithium-chlorine", "sodium-chlorine", "potassium-chlorine"},
        )
        self.assertTrue(all(item["source_ids"] for item in chlorine_alkali_reactions))
        self.assertEqual(halogens, {"F", "Cl", "Br", "I"})
        self.assertEqual(len(group_one_halide_reactions), 12)
        self.assertEqual(
            {item["reaction_id"] for item in sodium_chlorine_matches},
            {"sodium-chlorine"},
        )
        self.assertEqual(unsupported_matches, [])


if __name__ == "__main__":
    unittest.main()
