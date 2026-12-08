from __future__ import annotations

import base64
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List

import streamlit as st
from openai import OpenAIError
from streamlit.errors import StreamlitSecretNotFoundError

from ai_tutor import TutorResponseError, create_tutor_response
from chemistry import (
    ChemistryInputError,
    BalanceResult,
    balance_equation,
    parse_reactants,
    reaction_matches_reactants,
)
from database import (
    DEFAULT_DATABASE,
    get_element,
    get_elements,
    get_notes,
    get_reactions,
    get_sources,
    initialize_database,
)


GROUPS = (1, 2, 4, 6, 7)
NAVIGATION = ("Home", "Balance", "Elements", "Reactions", "AI Tutor", "Notes", "Profile")
ASSET_DIRECTORY = Path(__file__).parent / "assets"
TAB_BACKGROUNDS = {
    "Home": "chemistry-lab.png",
    "Balance": "lab-scientist.png",
    "Elements": "molecule.png",
    "Reactions": "chemistry-reactions.png",
    "AI Tutor": "lab-scientist.png",
    "Notes": "molecule.png",
    "Profile": "lab-scientist.png",
}
TAB_BACKGROUND_OVERLAYS = {
    "Home": 0.84,
    "Balance": 0.88,
    "Elements": 0.88,
    "Reactions": 0.92,
    "AI Tutor": 0.88,
    "Notes": 0.88,
    "Profile": 0.88,
}
REACTION_CATEGORIES = {
    "water": "Water",
    "oxidation": "Air / oxygen",
    "acid": "Acids",
    "alkali": "Alkalis",
}

st.set_page_config(
    page_title="Chemistry Calc | Inorganic Chemistry",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data(show_spinner=False)
def _image_data_uri(filename: str) -> str:
    image_path = ASSET_DIRECTORY / filename
    if not image_path.is_file():
        raise FileNotFoundError(f"Required app image is missing: {image_path}")
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


st.markdown(
    """
    <style>
      :root {
        --navy: #102b46;
        --teal: #18a999;
        --blue: #3285d6;
        --ink: #1d2a37;
        --muted: #64748b;
        --surface: #f4f7fa;
      }
      [data-testid="stAppViewContainer"] {
        background: var(--surface);
        color: var(--ink);
      }
      [data-testid="stHeader"], footer { visibility: hidden; }
      .block-container {
        max-width: 1120px;
        padding: 1.6rem 1.2rem 6rem;
      }
      [data-testid="stMain"] { background: transparent; }
      .chem-banner {
        min-height: 170px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: 1.4rem 2rem;
        margin: 0 0 1rem;
        border-radius: 20px;
        color: white;
        text-shadow: 0 2px 10px rgba(0, 0, 0, .35);
        background-position: center;
        background-size: cover;
      }
      .chem-banner p { margin: 0; }
      .chem-banner .banner-kicker {
        color: #d7f7ff;
        font-size: .82rem;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
      }
      .chem-banner h1 {
        margin: .25rem 0;
        color: white;
        font-size: clamp(2rem, 5vw, 3rem);
      }
      .chem-banner .banner-subtitle { color: #f0fbff; }
      div[data-testid="stRadio"] {
        position: fixed;
        z-index: 999;
        left: 0;
        right: 0;
        bottom: 0;
        padding: .55rem max(1rem, calc((100vw - 1120px) / 2));
        background: var(--navy);
        box-shadow: 0 -5px 20px rgba(16, 43, 70, .12);
      }
      div[data-testid="stRadio"] > div[role="radiogroup"] {
        justify-content: space-around;
        gap: .35rem;
      }
      div[data-testid="stRadio"] label {
        color: #e7f0f8 !important;
        border-radius: 999px;
        padding: .4rem .8rem;
      }
      div[data-testid="stRadio"] label:has(input:checked) {
        color: white !important;
        background: #18a999;
      }
      div[data-testid="stButton"] button[kind="primary"] {
        background: var(--teal);
        border-color: var(--teal);
      }
      .app-kicker {
        color: var(--teal);
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
      }
      .app-subtitle { color: var(--muted); }
      @media (max-width: 640px) {
        .block-container { padding: 1rem .75rem 6.5rem; }
        .chem-banner {
          min-height: 145px;
          padding: 1rem 1.1rem;
          border-radius: 14px;
        }
        div[data-testid="stRadio"] { padding: .45rem .25rem; }
        div[data-testid="stRadio"] > div[role="radiogroup"] {
          gap: 0;
          justify-content: space-between;
        }
        div[data-testid="stRadio"] label {
          padding: .45rem .25rem;
          font-size: .75rem;
        }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

initialize_database()


def _set_navigation(section: str) -> None:
    st.session_state["main_navigation"] = section


def _set_element(symbol: str) -> None:
    st.session_state["selected_element"] = symbol
    st.session_state["element_selector"] = symbol


def _render_sources(source_ids: Iterable[str]) -> None:
    sources = get_sources(source_ids)
    if not sources:
        st.caption("Source details are being curated.")
        return
    st.markdown("**Sources**")
    for source in sources:
        st.markdown(
            f"- [{source['title']}]({source['url']}) — {source['organization']}"
        )


def _render_reaction(reaction: Dict[str, Any]) -> None:
    element = get_element(reaction["element_symbol"])
    element_name = element["name"] if element else reaction["element_symbol"]
    title = (
        f"{element_name}: {reaction['category'].title()} — "
        f"{reaction['reagent']} ({reaction['condition']})"
    )
    with st.expander(title):
        st.code(reaction["equation"], language=None)
        if reaction["explanation"]:
            st.write(reaction["explanation"])
        if reaction["observation"]:
            st.markdown(f"**Typical observation:** {reaction['observation']}")
        if reaction["concentration"] != "not specified":
            st.caption(f"Concentration: {reaction['concentration']}")
        _render_sources(reaction["source_ids"])


def _record_result(result: BalanceResult) -> None:
    history = st.session_state.setdefault("equation_history", [])
    entry = {
        "original": result.original_equation,
        "balanced": result.balanced_equation,
    }
    if not history or history[0] != entry:
        history.insert(0, entry)
    st.session_state["equation_history"] = history[:50]


def _remember_item(session_key: str, item: str) -> None:
    saved = st.session_state.setdefault(session_key, [])
    if item not in saved:
        saved.insert(0, item)
    st.session_state[session_key] = saved[:50]


def _render_balance_result(result: BalanceResult) -> None:
    st.subheader("Balanced equation")
    st.code(result.balanced_equation, language=None)

    st.markdown("**Balancing explanation**")
    for step in result.explanation:
        st.markdown(f"- {step}")

    if result.conservation_equations:
        with st.expander("Conservation equations"):
            for equation in result.conservation_equations:
                st.code(equation, language=None)

    rows = [
        {"Element": element, "Reactants": left, "Products": right}
        for element, (left, right) in result.atom_counts.items()
    ]
    if result.charge_counts != (0, 0):
        rows.append(
            {
                "Element": "Total charge",
                "Reactants": result.charge_counts[0],
                "Products": result.charge_counts[1],
            }
        )
    st.markdown("**Verification**")
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.success("Atom counts and total charge are conserved.")

    if st.button("Save equation", key="save_current_equation"):
        favorites = st.session_state.setdefault("favorite_equations", [])
        if result.balanced_equation not in favorites:
            favorites.insert(0, result.balanced_equation)
        st.session_state["favorite_equations"] = favorites[:50]
        st.toast("Saved for this session.")


def _render_home(elements: List[Dict[str, Any]]) -> None:
    st.markdown('<p class="app-kicker">Explore · Calculate · Understand</p>', unsafe_allow_html=True)
    st.title("Your inorganic chemistry companion")
    st.markdown(
        '<p class="app-subtitle">Balance equations, explore elements, and learn from '
        "source-backed reaction records.</p>",
        unsafe_allow_html=True,
    )

    search = st.text_input(
        "Search elements, reactions or notes",
        placeholder="Try magnesium, group 6, oxidation, or periodicity",
        key="home_search",
    )
    if search.strip():
        term = search.casefold()
        group_match = re.search(r"\bgroup\s*(\d{1,2})\b", term)
        group_number = int(group_match.group(1)) if group_match else None
        matches = [
            item
            for item in elements
            if term in item["name"].casefold()
            or term == item["symbol"].casefold()
            or (
                group_number is not None
                and item["group_number"] == group_number
            )
        ]
        if matches:
            st.markdown("**Matching elements**")
            st.dataframe(
                [
                    {
                        "Element": f"{item['name']} ({item['symbol']})",
                        "Group": item["group_number"],
                        "Period": item["period"],
                        "Category": item["category"],
                    }
                    for item in matches
                ],
                hide_index=True,
                use_container_width=True,
            )
        reactions = [
            item
            for item in get_reactions()
            if term in item["equation"].casefold()
            or term in item["reagent"].casefold()
            or term in item["explanation"].casefold()
        ]
        for reaction in reactions[:5]:
            _render_reaction(reaction)
        notes = [
            item
            for item in get_notes()
            if term in item["title"].casefold() or term in item["content"].casefold()
        ]
        for note in notes[:5]:
            with st.expander(f"Note: {note['title']}"):
                st.write(note["content"])
                _render_sources(note["source_ids"])

    st.markdown("### Start here")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.button(
            "Balance an equation",
            type="primary",
            use_container_width=True,
            on_click=_set_navigation,
            args=("Balance",),
        )
    with col2:
        st.button(
            "Explore elements",
            use_container_width=True,
            on_click=_set_navigation,
            args=("Elements",),
        )
    with col3:
        st.button(
            "Find a reaction",
            use_container_width=True,
            on_click=_set_navigation,
            args=("Reactions",),
        )

    st.markdown("### In this first release")
    st.write(
        "The main focus is modern groups 1, 2, 4, 6 and 7. The full period 3 is "
        "also included for across-period comparisons. Modern groups 4, 6 and 7 are "
        "transition-metal groups. Fluorine, chlorine, bromine and iodine are also "
        "included for group 1 halide reactions. Product prediction uses curated, "
        "condition-aware records and reports when a sourced match is unavailable."
    )
    st.info(
        "For learning only. Reaction records are not laboratory instructions; "
        "concentrated acids, alkalis and reactive metals can be hazardous."
    )


def _render_balance() -> None:
    st.title("Equation balancer")
    st.write(
        "Enter the reactants and products you intend to represent. The calculator "
        "balances atoms and, for ionic equations, total charge."
    )
    equation = st.text_input(
        "Unbalanced equation",
        placeholder="Mg + O2 -> MgO",
        key="equation_input",
    )
    st.caption(
        "Use + between compounds and -> between sides. Write ionic charges with a "
        "caret, for example Fe^3+ or SO4^2-; phases such as (aq) are supported."
    )

    if st.button("Balance equation", type="primary"):
        try:
            result = balance_equation(equation)
        except ChemistryInputError as error:
            st.session_state.pop("balance_result", None)
            st.error(str(error))
        else:
            st.session_state["balance_result"] = result
            _record_result(result)

    result = st.session_state.get("balance_result")
    if result and result.original_equation == equation:
        _render_balance_result(result)
    elif result and result.original_equation != equation:
        st.caption("Balance the edited equation to update the result.")


def _render_elements(elements: List[Dict[str, Any]]) -> None:
    st.title("Periodic table & element library")
    st.write(
        "Explore modern groups 1, 2, 4, 6 and 7, plus the full period 3. Element "
        "data also includes fluorine, bromine and iodine for group 1 halide examples. "
        "Reaction coverage is shown explicitly so missing records are not mistaken "
        "for no reaction."
    )

    group_columns = st.columns(len(GROUPS) + 1)
    group_columns[0].markdown("**Period**")
    for column, group_number in zip(group_columns[1:], GROUPS):
        column.markdown(f"**Group {group_number}**")

    by_position = {(item["period"], item["group_number"]): item for item in elements}
    for period in range(1, 8):
        row = st.columns(len(GROUPS) + 1)
        row[0].markdown(f"**{period}**")
        for column, group_number in zip(row[1:], GROUPS):
            item = by_position.get((period, group_number))
            if item:
                column.button(
                    f"{item['symbol']} · {item['atomic_number']}",
                    key=f"element_{item['symbol']}",
                    use_container_width=True,
                    on_click=_set_element,
                    args=(item["symbol"],),
                )
            else:
                column.caption("—")

    period3 = [item for item in elements if item["period"] == 3]
    if period3:
        with st.expander("Compare the full Period 3 row", expanded=True):
            st.info(
                "Across Period 3, atomic radius generally decreases and metallic "
                "character declines. The oxides shift from basic through amphoteric "
                "to acidic; argon is chemically very unreactive."
            )
            st.dataframe(
                [
                    {
                        "Element": f"{item['name']} ({item['symbol']})",
                        "Group": item["group_number"],
                        "Block": item["block"],
                        "Category": item["category"],
                        "Oxidation states": ", ".join(
                            str(value) for value in item["oxidation_states"]
                        ),
                    }
                    for item in period3
                ],
                hide_index=True,
                use_container_width=True,
            )
            period3_note = next(
                (
                    note
                    for note in get_notes(category="Periodicity")
                    if note["note_id"] == "period-3-periodicity"
                ),
                None,
            )
            if period3_note:
                _render_sources(period3_note["source_ids"])

    if not elements:
        st.warning("The element reference data is still being curated.")
        return

    symbols = [item["symbol"] for item in elements]
    current_symbol = st.session_state.get("selected_element", symbols[0])
    if current_symbol not in symbols:
        current_symbol = symbols[0]
    selected_symbol = st.selectbox(
        "Element",
        symbols,
        index=symbols.index(current_symbol),
        format_func=lambda symbol: (
            f"{get_element(symbol)['name']} ({symbol}) · Group "
            f"{get_element(symbol)['group_number']}"
        ),
        key="element_selector",
    )
    st.session_state["selected_element"] = selected_symbol
    element = get_element(selected_symbol)
    if not element:
        st.error("This element is not in the curated library.")
        return

    st.subheader(f"{element['name']} ({element['symbol']})")
    if st.button(
        "Save element",
        key=f"save_element_{selected_symbol}",
    ):
        _remember_item("favorite_elements", selected_symbol)
        st.toast("Element saved for this session.")
    recent_topics = st.session_state.setdefault("recent_topics", [])
    topic = f"{element['name']} ({element['symbol']})"
    if topic in recent_topics:
        recent_topics.remove(topic)
    recent_topics.insert(0, topic)
    st.session_state["recent_topics"] = recent_topics[:20]
    st.caption(
        f"Atomic number {element['atomic_number']} · Group {element['group_number']} · "
        f"Period {element['period']} · {element['block']}-block · {element['category']}"
    )
    property_columns = st.columns(3)
    property_columns[0].metric("Relative atomic mass", element["atomic_mass"] or "—")
    property_columns[1].metric(
        "Physical state", element["physical_state"] or "Not listed"
    )
    property_columns[2].metric(
        "Oxidation states",
        ", ".join(str(value) for value in element["oxidation_states"]) or "Not listed",
    )

    if element["electron_configuration"]:
        st.markdown(f"**Electron configuration:** `{element['electron_configuration']}`")
    if element["appearance"]:
        st.markdown(f"**Appearance:** {element['appearance']}")
    if element["periodicity_note"]:
        st.markdown("**Periodic behaviour**")
        st.write(element["periodicity_note"])
    if element["everyday_uses"]:
        st.markdown("**Uses and applications**")
        st.write(element["everyday_uses"])
    if element["general_note"]:
        st.caption(element["general_note"])

    element_reactions = get_reactions(element_symbol=selected_symbol)
    if element_reactions:
        st.markdown("**Documented reactions**")
        for reaction in element_reactions:
            _render_reaction(reaction)
    else:
        st.info("No reaction record for this element has been curated yet.")
    _render_sources(element["source_ids"])

    st.markdown("### Compare elements")
    comparison_symbols = st.multiselect(
        "Choose elements to compare",
        symbols,
        default=[selected_symbol],
        format_func=lambda symbol: f"{get_element(symbol)['name']} ({symbol})",
        key="element_comparison",
    )
    if comparison_symbols:
        compared = [get_element(symbol) for symbol in comparison_symbols]
        st.dataframe(
            [
                {
                    "Element": f"{item['name']} ({item['symbol']})",
                    "Group": item["group_number"],
                    "Period": item["period"],
                    "Category": item["category"],
                    "Atomic mass": item["atomic_mass"] or "—",
                    "Oxidation states": ", ".join(
                        str(value) for value in item["oxidation_states"]
                    ),
                }
                for item in compared
                if item
            ],
            hide_index=True,
            use_container_width=True,
        )


def _render_reactions(elements: List[Dict[str, Any]]) -> None:
    st.title("Reaction library & predictor")
    st.write(
        "Enter reactants to predict products from the source-backed reaction library. "
        "Each match includes its documented conditions; unsupported reactant sets are not guessed."
    )
    if not elements:
        st.warning("The reaction library is being populated from verified sources.")
        return

    st.subheader("Predict products from reactants")
    category_options = list(REACTION_CATEGORIES)
    with st.form("product_prediction_form"):
        reactants = st.text_input(
            "Reactants only",
            placeholder="Na + H2O",
            help="Use formulas separated by + with spaces, e.g. Na + H2O. Do not enter products or an arrow.",
        )
        prediction_category = st.selectbox(
            "Reaction type",
            category_options,
            format_func=lambda value: REACTION_CATEGORIES[value],
        )
        submitted = st.form_submit_button("Predict products", type="primary")

    if submitted:
        try:
            parse_reactants(reactants)
            category_matches = [
                reaction
                for reaction in get_reactions(category=prediction_category)
                if reaction_matches_reactants(reactants, reaction["equation"])
            ]
            all_matches = (
                category_matches
                if category_matches
                else [
                    reaction
                    for reaction in get_reactions()
                    if reaction_matches_reactants(reactants, reaction["equation"])
                ]
            )
        except ChemistryInputError as error:
            st.error(str(error))
        else:
            if category_matches:
                st.success("Found a source-backed product prediction.")
            elif all_matches:
                other_categories = sorted(
                    {
                        REACTION_CATEGORIES.get(item["category"], item["category"])
                        for item in all_matches
                    }
                )
                st.info(
                    "These reactants are documented under "
                    f"{', '.join(other_categories)}, not "
                    f"{REACTION_CATEGORIES[prediction_category]}."
                )
            else:
                st.info(
                    "No curated product rule matches these reactants. Try another "
                    "reaction type or use the Balance section for a known equation."
                )
            for reaction in all_matches:
                _render_reaction(reaction)

    st.divider()
    st.subheader("Browse verified reactions")
    element_symbols = [item["symbol"] for item in elements]
    symbols_with_records = {
        reaction["element_symbol"] for reaction in get_reactions()
    }
    default_element_index = next(
        (
            index
            for index, item in enumerate(elements)
            if item["symbol"] in symbols_with_records
        ),
        0,
    )
    element_symbol = st.selectbox(
        "Element",
        element_symbols,
        index=default_element_index,
        format_func=lambda symbol: f"{get_element(symbol)['name']} ({symbol})",
        key="reaction_element",
    )
    category = st.selectbox(
        "Reaction type",
        category_options,
        format_func=lambda value: REACTION_CATEGORIES[value],
        key="reaction_category",
    )
    records = get_reactions(element_symbol=element_symbol, category=category)
    if not records:
        st.info(
            "No verified record matches this element and reaction type yet. "
            "Try another element or reaction type, or browse the full library below."
        )
    else:
        reagent_options = sorted({item["reagent"] for item in records})
        reagent = st.selectbox(
            "Reagent",
            reagent_options,
            key=f"reaction_reagent_{element_symbol}_{category}",
        )
        reagent_records = [item for item in records if item["reagent"] == reagent]

        concentration_options = sorted(
            {item["concentration"] for item in reagent_records}
        )
        concentration = st.selectbox(
            "Concentration",
            concentration_options,
            key=f"reaction_concentration_{element_symbol}_{category}_{reagent}",
        )
        condition_options = sorted(
            {
                item["condition"]
                for item in reagent_records
                if item["concentration"] == concentration
            }
        )
        condition = st.selectbox(
            "Conditions",
            condition_options,
            key=(
                f"reaction_condition_{element_symbol}_{category}_{reagent}_"
                f"{concentration}"
            ),
        )
        matches = [
            item
            for item in reagent_records
            if item["concentration"] == concentration
            and item["condition"] == condition
        ]
        for reaction in matches:
            _render_reaction(reaction)

    st.markdown("### Browse all curated reactions")
    all_reactions = get_reactions(category=category)
    if all_reactions:
        browse_groups = sorted(
            {
                item["group_number"]
                for item in elements
                if item["group_number"] in GROUPS or item["period"] == 3
            }
        )
        selected_group = st.selectbox(
            "Filter by group",
            ["All curated groups", *[str(group) for group in browse_groups]],
            key="reaction_group_filter",
        )
        if selected_group != "All curated groups":
            group_number = int(selected_group)
            group_symbols = {
                item["symbol"]
                for item in elements
                if item["group_number"] == group_number
            }
            all_reactions = [
                item for item in all_reactions if item["element_symbol"] in group_symbols
            ]
        for reaction in all_reactions:
            _render_reaction(reaction)
    else:
        st.caption("No sourced reaction records are available in this category yet.")


def _render_notes() -> None:
    st.title("Inorganic chemistry notes")
    notes = get_notes()
    if not notes:
        st.info("Source-backed learning notes are being prepared.")
        return
    categories = sorted({note["category"] for note in notes})
    selected_category = st.selectbox("Topic", categories, key="notes_category")
    for note in get_notes(category=selected_category):
        with st.expander(note["title"], expanded=True):
            if st.button("Bookmark note", key=f"bookmark_note_{note['note_id']}"):
                _remember_item("bookmarked_notes", note["note_id"])
                st.toast("Note bookmarked for this session.")
            recent_topics = st.session_state.setdefault("recent_topics", [])
            if note["title"] in recent_topics:
                recent_topics.remove(note["title"])
            recent_topics.insert(0, note["title"])
            st.session_state["recent_topics"] = recent_topics[:20]
            st.write(note["content"])
            _render_sources(note["source_ids"])

    st.markdown("### Suggested further reading")
    st.markdown(
        "- [Demystifying Inorganic Chemistry (2022) — Scribd]"
        "(https://www.scribd.com/document/724395782/Demystifying-Inorganic-Chemistry-2022-1)"
    )
    st.markdown(
        "- [A-Level Chemistry, 4th ed., E. N. Ramsden (ISBN 9780748752997)]"
        "(https://openlibrary.org/isbn/9780748752997)"
    )
    st.markdown(
        "- [Chemistry in Context, 6th ed., Graham C. Hill and John S. Holman "
        "(ISBN 9781408514962)](https://openlibrary.org/isbn/9781408514962)"
    )
    st.caption(
        "This is a reading link only. The app does not import textbook text; its "
        "learning notes are original explanations linked to their sources."
    )


def _get_openai_api_key() -> str:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if api_key:
        return api_key.strip()
    try:
        api_key = st.secrets.get("OPENAI_API_KEY", "")
    except StreamlitSecretNotFoundError:
        return ""
    return api_key.strip() if isinstance(api_key, str) else ""


def _build_tutor_reference_context() -> str:
    notes = get_notes()
    reactions = get_reactions()
    source_ids = {
        source_id
        for record in [*notes, *reactions]
        for source_id in record["source_ids"]
    }
    sources = {
        source["source_id"]: source
        for source in get_sources(source_ids)
    }
    elements_by_symbol = {item["symbol"]: item["name"] for item in get_elements()}

    context_lines = ["LEARNING NOTES"]
    for note in notes:
        source_links = ", ".join(
            f"{sources[source_id]['title']}: {sources[source_id]['url']}"
            for source_id in note["source_ids"]
            if source_id in sources
        )
        context_lines.append(
            f"- {note['title']}: {note['content']} Sources: {source_links or 'none'}"
        )

    context_lines.append("CURATED REACTIONS")
    for reaction in reactions:
        element_name = elements_by_symbol.get(
            reaction["element_symbol"], reaction["element_symbol"]
        )
        source_links = ", ".join(
            f"{sources[source_id]['title']}: {sources[source_id]['url']}"
            for source_id in reaction["source_ids"]
            if source_id in sources
        )
        context_lines.append(
            f"- {element_name}; type {reaction['category']}; reagent "
            f"{reaction['reagent']}; condition {reaction['condition']}; "
            f"equation {reaction['equation']}; {reaction['explanation']} "
            f"Sources: {source_links or 'none'}"
        )
    return "\n".join(context_lines)


def _render_ai_tutor() -> None:
    st.title("GPT Chemistry Tutor")
    st.write(
        "Ask questions about A-level inorganic chemistry, reaction patterns, "
        "periodicity, or how to balance an equation."
    )
    st.caption(
        "Your question and the app's curated chemistry references are sent to "
        "OpenAI when you submit. API usage may incur charges; do not enter personal "
        "or sensitive information."
    )

    messages = st.session_state.setdefault("tutor_messages", [])
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    api_key = _get_openai_api_key()
    if not api_key:
        st.info(
            "The question box is available below, but GPT replies require "
            "OPENAI_API_KEY in your environment or Streamlit secrets."
        )

    question = st.chat_input("Ask a chemistry question")
    if not question:
        return
    if not api_key:
        st.error(
            "Your question was not sent. Configure OPENAI_API_KEY and restart "
            "the app to enable GPT responses."
        )
        return

    with st.chat_message("user"):
        st.markdown(question)
    history = messages[-8:]
    messages.append({"role": "user", "content": question})
    try:
        with st.spinner("Thinking through the chemistry..."):
            answer = create_tutor_response(
                question,
                history,
                _build_tutor_reference_context(),
                api_key,
            )
    except (OpenAIError, TutorResponseError) as error:
        st.error(f"The GPT tutor could not respond: {error}")
        return

    messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)


def _render_profile() -> None:
    st.title("Profile & saved content")
    st.caption(
        "This MVP keeps saved equations, favorites, bookmarks and history in the "
        "current Streamlit session. It does not create an account or sync data across devices."
    )
    favorites = st.session_state.get("favorite_equations", [])
    st.markdown("### Saved equations")
    if favorites:
        for equation in favorites:
            st.code(equation, language=None)
    else:
        st.caption("No saved equations in this session.")

    st.markdown("### Favorite elements")
    favorite_elements = st.session_state.get("favorite_elements", [])
    if favorite_elements:
        for symbol in favorite_elements:
            element = get_element(symbol)
            if element:
                st.write(f"{element['name']} ({symbol})")
    else:
        st.caption("No favorite elements in this session.")

    st.markdown("### Bookmarked notes")
    bookmarked_ids = st.session_state.get("bookmarked_notes", [])
    note_lookup = {note["note_id"]: note for note in get_notes()}
    if bookmarked_ids:
        for note_id in bookmarked_ids:
            note = note_lookup.get(note_id)
            if note:
                with st.expander(note["title"]):
                    st.write(note["content"])
                    _render_sources(note["source_ids"])
    else:
        st.caption("No bookmarked notes in this session.")

    st.markdown("### Recently viewed topics")
    recent_topics = st.session_state.get("recent_topics", [])
    if recent_topics:
        for topic in recent_topics:
            st.write(f"- {topic}")
    else:
        st.caption("No recently viewed topics in this session.")

    history = st.session_state.get("equation_history", [])
    st.markdown("### Recent calculations")
    if history:
        st.dataframe(history, hide_index=True, use_container_width=True)
    else:
        st.caption("No calculations in this session.")

    if st.button("Clear saved items and history"):
        st.session_state["favorite_equations"] = []
        st.session_state["favorite_elements"] = []
        st.session_state["bookmarked_notes"] = []
        st.session_state["equation_history"] = []
        st.session_state["recent_topics"] = []
        st.session_state.pop("balance_result", None)
        st.toast("Session history cleared.")

    st.markdown("### About Chemistry Calc")
    st.write(
        "An A-level inorganic chemistry learning and calculation tool. Reaction "
        "predictions are limited to individually curated records with linked sources."
    )


elements = get_elements(DEFAULT_DATABASE)
st.markdown(
    '<header class="chem-banner">'
    '<p class="banner-kicker">Explore · Experiment · Discover</p>'
    '<h1>Chemistry Calc</h1>'
    '<p class="banner-subtitle">Your A-level inorganic chemistry companion</p>'
    "</header>",
    unsafe_allow_html=True,
)
navigation = st.radio(
    "Main navigation",
    NAVIGATION,
    horizontal=True,
    label_visibility="collapsed",
    key="main_navigation",
)

banner_image = _image_data_uri("chemistry-banner.png")
tab_image = _image_data_uri(TAB_BACKGROUNDS[navigation])
tab_overlay = TAB_BACKGROUND_OVERLAYS[navigation]
st.markdown(
    f"""
    <style>
      .chem-banner {{
        background-image:
          linear-gradient(90deg, rgba(7, 42, 69, .62), rgba(7, 42, 69, .15)),
          url("{banner_image}");
      }}
      [data-testid="stAppViewContainer"] {{
        background-image:
          linear-gradient(rgba(244, 247, 250, {tab_overlay}), rgba(244, 247, 250, {tab_overlay})),
          url("{tab_image}");
        background-position: center;
        background-size: cover;
        background-attachment: fixed;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)

if navigation == "Home":
    _render_home(elements)
elif navigation == "Balance":
    _render_balance()
elif navigation == "Elements":
    _render_elements(elements)
elif navigation == "Reactions":
    _render_reactions(elements)
elif navigation == "AI Tutor":
    _render_ai_tutor()
elif navigation == "Notes":
    _render_notes()
else:
    _render_profile()
