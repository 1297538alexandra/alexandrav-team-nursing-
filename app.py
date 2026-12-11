import json
import math
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Career Venture Lab — NUR-2 (Precalculus)",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Deterministic Money & Math Engine (Decimal cents + Precalculus NUR-2 rules)
# ---------------------------------------------------------------------------

TWO_PLACES = Decimal("0.01")


def d(val: Any) -> Decimal:
    """Convert numeric input cleanly to 2-decimal USD Decimal."""
    return Decimal(str(val)).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def fmt_usd(val: Decimal) -> str:
    sign = "-" if val < 0 else ""
    return f"{sign}${abs(val):,.2f}"


def compute_nur_capacity(staff_hours: float, hours_per_unit: float, venue_seats: int) -> int:
    """NUR-2 derived capacity: min(floor(staff_hours / hours_per_unit), venue_seats)."""
    if hours_per_unit <= 0:
        return 0
    staff_cap = math.floor(staff_hours / hours_per_unit)
    return max(0, min(staff_cap, int(venue_seats)))


def simulate_nur_month(
    requested: int,
    base_price: Decimal,
    staff_hours: float,
    hours_per_unit: float,
    venue_seats: int,
    no_show_rate: float,
    var_costs: Dict[str, Decimal],
    fixed_costs: Dict[str, Decimal],
    ad_cost: Decimal = Decimal("0.00"),
    opening_cash: Decimal = Decimal("4000.00"),
    refund_amount: Decimal = Decimal("0.00"),
    loan_cash: Decimal = Decimal("0.00"),
    loan_principal: Decimal = Decimal("0.00"),
    interest: Decimal = Decimal("0.00"),
    additional_capex: Decimal = Decimal("0.00"),
    new_owner_cash: Decimal = Decimal("0.00"),
    capacity_override: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Deterministic NUR-2 monthly algorithm (Handbook pp. 83-85):
    - booked = min(requested, floor(staff_hours / hours_per_unit), venue_seats)
      (or min(requested, capacity_override) when explicitly in Fixture Mode)
    - attended = floor(booked * (1 - no_show_rate))
    - sold = attended
    - Revenue = price * sold
    - Variable expense = sold * sum(var_costs)
    - Fixed expense = sum(fixed_costs)
    - Operating profit = revenue - variable_expense - fixed_expense - ad_cost
    - Net profit = operating_profit - interest
    - Ending cash = opening_cash + revenue - refund_amount - variable_expense - fixed_expense
                    - ad_cost - interest - loan_principal - additional_capex
                    + new_owner_cash + loan_cash
    """
    req = max(0, int(requested))
    derived_cap = compute_nur_capacity(staff_hours, hours_per_unit, venue_seats)
    effective_cap = int(capacity_override) if capacity_override is not None else derived_cap

    booked = min(req, effective_cap)
    attended = math.floor(booked * (1.0 - float(no_show_rate)))
    sold = max(0, attended)
    unserved_demand = max(0, req - booked)
    no_shows = max(0, booked - attended)

    var_per_unit = sum((d(v) for v in var_costs.values()), Decimal("0.00"))
    fixed_total = sum((d(v) for v in fixed_costs.values()), Decimal("0.00"))
    ad = d(ad_cost)
    price = d(base_price)

    gross_revenue = (price * Decimal(sold)).quantize(TWO_PLACES)
    net_revenue = (gross_revenue - d(refund_amount)).quantize(TWO_PLACES)
    var_expense = (var_per_unit * Decimal(sold)).quantize(TWO_PLACES)
    total_operating_expense = (var_expense + fixed_total + ad).quantize(TWO_PLACES)
    operating_profit = (net_revenue - total_operating_expense).quantize(TWO_PLACES)
    net_profit = (operating_profit - d(interest)).quantize(TWO_PLACES)

    ending_cash = (
        d(opening_cash)
        + net_revenue
        - var_expense
        - fixed_total
        - ad
        - d(interest)
        - d(loan_principal)
        - d(additional_capex)
        + d(new_owner_cash)
        + d(loan_cash)
    ).quantize(TWO_PLACES)

    return {
        "requested": req,
        "derived_capacity": derived_cap,
        "effective_capacity": effective_cap,
        "booked": booked,
        "attended": attended,
        "sold": sold,
        "no_shows": no_shows,
        "unserved_demand": unserved_demand,
        "variable_per_unit": str(var_per_unit),
        "gross_revenue": str(gross_revenue),
        "revenue": str(net_revenue),
        "variable_expense": str(var_expense),
        "fixed_expense": str(fixed_total),
        "marketing_expense": str(ad),
        "total_expense": str(total_operating_expense),
        "operating_profit": str(operating_profit),
        "net_profit": str(net_profit),
        "opening_cash": str(d(opening_cash)),
        "closing_cash": str(ending_cash),
        "loan_cash_in": str(d(loan_cash)),
        "loan_principal_paid": str(d(loan_principal)),
        "interest_paid": str(d(interest)),
        "capex_paid": str(d(additional_capex)),
        "owner_cash_in": str(d(new_owner_cash)),
    }


# ---------------------------------------------------------------------------
# Precalculus Math Models (Foundation, Applied, Advanced)
# ---------------------------------------------------------------------------


def average_cost_series(fixed_total: float, var_unit: float, capacity: int) -> pd.DataFrame:
    """Foundation: A(s) = F/s + v on 0 < s <= capacity (s=0 undefined)."""
    max_s = max(1, int(capacity))
    s_vals = np.arange(1, max_s + 1, dtype=float)
    c_vals = fixed_total + var_unit * s_vals
    a_vals = c_vals / s_vals
    return pd.DataFrame(
        {
            "attended_seats_s": s_vals.astype(int),
            "total_cost_C": np.round(c_vals, 2),
            "average_cost_A": np.round(a_vals, 2),
        }
    )


def composed_price_series(
    d0: float, p0: float, fixed_total: float, var_unit: float, capacity: int
) -> Tuple[pd.DataFrame, Optional[float]]:
    """
    Applied: q(p) = max(0, 2*D0 - (D0/p0)*p), s(p) = min(capacity, q(p)),
    R(p) = p*s(p), C(s(p)) = F + v*s(p), P(p) = R(p) - C(s(p)) on 0 <= p <= 2*p0.
    """
    p_max = 2.0 * p0
    prices = np.linspace(0.0, p_max, 81)
    slope = d0 / p0 if p0 > 0 else 0.0
    q_demand = np.maximum(0.0, 2.0 * d0 - slope * prices)
    s_cont = np.minimum(float(capacity), q_demand)
    r_cont = prices * s_cont
    c_cont = fixed_total + var_unit * s_cont
    p_cont = r_cont - c_cont

    breakpoint_p = p0 * (2.0 - (float(capacity) / d0)) if d0 > 0 else None
    if breakpoint_p is not None and not (0.0 <= breakpoint_p <= p_max):
        breakpoint_p = None

    df = pd.DataFrame(
        {
            "price_p": np.round(prices, 2),
            "demand_q_p": np.round(q_demand, 2),
            "continuous_sales_s_p": np.round(s_cont, 2),
            "integer_sales_floor": np.floor(s_cont).astype(int),
            "continuous_revenue_R": np.round(r_cont, 2),
            "continuous_cost_C": np.round(c_cont, 2),
            "continuous_profit_P": np.round(p_cont, 2),
        }
    )
    return df, breakpoint_p


def seasonal_trig_series(d0: float, capacity: int, amplitude: float = 0.20) -> pd.DataFrame:
    """
    Advanced: D(t) = D0 * (1 + 0.20 * sin(2*pi*(t - 1)/12)) for months t = 1..12.
    Peak at t = 4 (1.2 * D0), minimum at t = 10 (0.8 * D0), clipped at capacity.
    """
    t = np.arange(1, 13, dtype=int)
    raw_demand = d0 * (1.0 + amplitude * np.sin(2.0 * np.pi * (t - 1.0) / 12.0))
    clipped_cont = np.minimum(float(capacity), np.maximum(0.0, raw_demand))
    integer_realized = np.minimum(int(capacity), np.floor(np.maximum(0.0, raw_demand)).astype(int))
    unserved = np.maximum(0.0, raw_demand - clipped_cont)
    return pd.DataFrame(
        {
            "month_t": t,
            "modeled_demand_D_t": np.round(raw_demand, 2),
            "continuous_capped_sales": np.round(clipped_cont, 2),
            "integer_realized_sales": integer_realized,
            "unserved_demand": np.round(unserved, 2),
        }
    )


# ---------------------------------------------------------------------------
# Default State & Snapshot Management (Deterministic + Version/ID Guardrails)
# ---------------------------------------------------------------------------


def build_default_state() -> Dict[str, Any]:
    return {
        "team_id": "TEAM-NUR2",
        "course": "Precalculus",
        "pathway_id": "NUR-2",
        "business_name": "Nurse-led health education simulation",
        "snapshot_id": "snap-v1",
        "state_version": 1,
        "simulation_date": "2027-01-01",
        "base_period": "monthly",
        "working_days": 20,
        "currency": "USD",
        "random_seed": 2027,
        "selected_level": "Advanced",
        "teacher_approved_skills": [
            "Rational Average Cost & Asymptotes",
            "Function Composition & Domain Constraints",
            "Periodic Seasonal Demand Modeling",
        ],
        "level_by_skill": {
            "average_cost": "Foundation",
            "function_composition": "Applied",
            "seasonal_modeling": "Advanced",
        },
        "inputs": {
            "base_price": "25.00",
            "D0": 80,
            "staff_hours": 30.0,
            "hours_per_unit": 0.5,
            "venue_seats": 60,
            "no_show_rate": 0.0,
            "satisfaction_mean": 4.0,
        },
        "funding": {
            "owner_contribution": "6000.00",
            "equipment_assets": "1500.00",
            "pre_opening_expense": "500.00",
            "opening_inventory": "0.00",
            "opening_cash": "4000.00",
            "current_cash": "4000.00",
            "retained_earnings": "-500.00",
            "debt_balance": "0.00",
        },
        "cost_lines": {
            "variable": {
                "educator_delivery": "2.00",
                "materials": "2.00",
                "cleaning_consumables": "1.00",
            },
            "fixed": {
                "venue": "250.00",
                "scheduling_software": "100.00",
                "accessibility_support": "200.00",
                "admin_insurance_assumption": "150.00",
            },
        },
        "offerings": [
            {
                "offering_id": "OFF-1",
                "name": "General wellness education workshop",
                "unit": "workshop seat",
                "price": "25.00",
                "demand_rule": "q(p) = max(0, 160 - 3.2p)",
                "capacity_rule": "min(floor(staff_hours/hours_per_unit), venue_seats)",
            }
        ],
        "assumptions": [
            "Fictional nonclinical health education workshops only; no diagnosis or patient data.",
            "Simplified accrual with immediate payment; taxes and depreciation excluded at baseline.",
            "Unmet demand is lost; no backlog carried forward.",
        ],
        "sources": [
            "Career Venture Lab Student Handbook (November 2026), NUR-2 Package pp. 27, 69, 83-87."
        ],
        "ledger": [],
        "executed_run_ids": [],
        "campaigns": [],
        "decisions": [],
        "imported_recommendations": [],
    }


def validate_and_import_snapshot(raw_json: str, expected_team_id: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON format: {exc}", None

    required_keys = {
        "team_id",
        "course",
        "pathway_id",
        "snapshot_id",
        "state_version",
        "simulation_date",
        "inputs",
        "funding",
        "cost_lines",
        "ledger",
    }
    missing = required_keys - set(data.keys())
    if missing:
        return False, f"Rejected import: missing required fields {sorted(missing)}.", None

    if data.get("team_id") != expected_team_id:
        return (
            False,
            f"Rejected import: team_id mismatch (got '{data.get('team_id')}', expected '{expected_team_id}').",
            None,
        )

    if data.get("pathway_id") != "NUR-2":
        return False, f"Rejected import: expected pathway_id 'NUR-2', got '{data.get('pathway_id')}'.", None

    return True, f"Restored snapshot {data['snapshot_id']} (v{data['state_version']}).", data


def validate_recommendation_import(
    raw_json: str, current_state: Dict[str, Any]
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    try:
        rec = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON: {exc}", None

    required = {"role", "snapshot_id", "state_version", "question", "recommendation", "approval_status"}
    missing = required - set(rec.keys())
    if missing:
        return False, f"Rejected recommendation: missing {sorted(missing)}.", None

    if rec.get("team_id") and rec["team_id"] != current_state["team_id"]:
        return False, "Rejected recommendation: team_id does not match active business.", None

    if int(rec["state_version"]) != int(current_state["state_version"]):
        return (
            False,
            f"Rejected stale/mismatched recommendation: v{rec['state_version']} != active v{current_state['state_version']}.",
            None,
        )

    rec["approval_status"] = "pending"
    return True, "Recommendation imported with approval_status=pending (awaiting student approval).", rec


def execute_ledger_step(
    state: Dict[str, Any],
    run_id: str,
    sim_date: str,
    requested: int,
    ad_cost: Decimal = Decimal("0.00"),
    refund_amount: Decimal = Decimal("0.00"),
    loan_cash: Decimal = Decimal("0.00"),
    loan_principal: Decimal = Decimal("0.00"),
    interest: Decimal = Decimal("0.00"),
    additional_capex: Decimal = Decimal("0.00"),
    new_owner_cash: Decimal = Decimal("0.00"),
    capacity_override: Optional[int] = None,
    mode_label: str = "Normal Mode",
) -> Tuple[bool, str]:
    """Execute one simulation period idempotently using run_id."""
    if not run_id.strip():
        return False, "run_id is required to prevent duplicate ledger entries."
    if run_id in state["executed_run_ids"]:
        return False, f"Duplicate run_id '{run_id}' rejected: no new transaction recorded."

    inp = state["inputs"]
    opening_cash = d(state["funding"]["current_cash"])
    res = simulate_nur_month(
        requested=requested,
        base_price=d(inp["base_price"]),
        staff_hours=float(inp["staff_hours"]),
        hours_per_unit=float(inp["hours_per_unit"]),
        venue_seats=int(inp["venue_seats"]),
        no_show_rate=float(inp["no_show_rate"]),
        var_costs={k: d(v) for k, v in state["cost_lines"]["variable"].items()},
        fixed_costs={k: d(v) for k, v in state["cost_lines"]["fixed"].items()},
        ad_cost=ad_cost,
        opening_cash=opening_cash,
        refund_amount=refund_amount,
        loan_cash=loan_cash,
        loan_principal=loan_principal,
        interest=interest,
        additional_capex=additional_capex,
        new_owner_cash=new_owner_cash,
        capacity_override=capacity_override,
    )

    next_ver = int(state["state_version"]) + 1
    entry = {
        "transaction_id": f"TXN-{len(state['ledger']) + 1:03d}",
        "run_id": run_id,
        "date": sim_date,
        "mode": mode_label,
        "state_version": next_ver,
        **res,
    }
    state["ledger"].append(entry)
    state["executed_run_ids"].append(run_id)
    state["funding"]["current_cash"] = res["closing_cash"]
    state["funding"]["retained_earnings"] = str(
        (d(state["funding"]["retained_earnings"]) + d(res["net_profit"])).quantize(TWO_PLACES)
    )
    state["funding"]["debt_balance"] = str(
        max(Decimal("0.00"), d(state["funding"]["debt_balance"]) + d(loan_cash) - d(loan_principal))
    )
    state["funding"]["equipment_assets"] = str(
        (d(state["funding"]["equipment_assets"]) + d(additional_capex)).quantize(TWO_PLACES)
    )
    state["funding"]["owner_contribution"] = str(
        (d(state["funding"]["owner_contribution"]) + d(new_owner_cash)).quantize(TWO_PLACES)
    )
    state["state_version"] = next_ver
    state["snapshot_id"] = f"snap-v{next_ver}"
    state["simulation_date"] = sim_date
    return True, f"Recorded {entry['transaction_id']} ({mode_label}) -> state_version v{next_ver}."


# ---------------------------------------------------------------------------
# Initialize Session State
# ---------------------------------------------------------------------------

if "venture_state" not in st.session_state:
    st.session_state.venture_state = build_default_state()

state = st.session_state.venture_state

# ---------------------------------------------------------------------------
# Header & Persistent Status Bar
# ---------------------------------------------------------------------------

st.title("Career Venture Lab — Nurse-Led Health Education Simulation (NUR-2)")
st.caption(
    "Stage 1 Build | Course: Precalculus | Level: Advanced | Fictional Nonclinical Educational Simulation Only"
)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Team / Pathway", f"{state['team_id']} ({state['pathway_id']})")
m2.metric("State Version", f"v{state['state_version']} ({state['snapshot_id']})")
m3.metric("Current Cash", fmt_usd(d(state["funding"]["current_cash"])))
m4.metric("Retained Earnings", fmt_usd(d(state["funding"]["retained_earnings"])))
derived_cap_now = compute_nur_capacity(
    state["inputs"]["staff_hours"],
    state["inputs"]["hours_per_unit"],
    state["inputs"]["venue_seats"],
)
m5.metric("Derived Monthly Capacity", f"{derived_cap_now} seats")

st.info(
    "**Build Status (Stage 1 Active):** Overview, Inputs & Funding, Precalculus Math Skills & Levels, "
    "Deterministic Ledger & Fixture Replay, and JSON Save/Restore are live. "
    "**Stage 2–4 Modules (Not Yet Implemented):** Full Report Center PDFs, Costed Marketing Studio, "
    "Frozen Snapshot Practice Assessments, and Fictional Storefront."
)

# ---------------------------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------------------------

tabs = st.tabs(
    [
        "1. Overview & System Map",
        "2. Inputs & Funding",
        "3. Precalculus Math & Levels",
        "4. Ledger & Fixture Tests",
        "5. Snapshot Save / Restore & AI Handoff",
    ]
)

# ===========================================================================
# TAB 1: OVERVIEW & SYSTEM MAP
# ===========================================================================
with tabs[0]:
    st.subheader("Business Operating Model & Departmental System Map")
    st.markdown(
        """
        **Offering:** General wellness education workshop (`$25/seat` baseline) — fictional general health education only (no diagnosis, treatment, or real patient data).

        **Feedback Loop & Handoff Map:**
        `Marketing Campaign (Student Approved) -> Requested Demand -> Capacity Check [min(staff_hours/0.5, venue_seats)] -> Attended Seats [floor(booked * (1 - no_show_rate))] -> Ledger & Cash Update -> Reviewer Verification`

        * **Automated in App:** Deterministic capacity clipping, no-show rounding, revenue/cost/cash ledger updates, Precalculus curves, and duplicate `run_id` / stale version checks.
        * **Student-Managed:** Parameter edits, level approval requests, fixture vs. normal mode switches, AI specialist handoffs, and final decision approvals.
        """
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Opening Balance Sheet Check (Post-Startup)")
        eq = d(state["funding"]["owner_contribution"])
        debt = d(state["funding"]["debt_balance"])
        re = d(state["funding"]["retained_earnings"])
        cash = d(state["funding"]["current_cash"])
        equip = d(state["funding"]["equipment_assets"])
        inv = d(state["funding"]["opening_inventory"])
        total_assets = cash + equip + inv
        total_liab_eq = debt + eq + re
        bal_df = pd.DataFrame(
            [
                {"Account": "Cash", "Side": "Asset", "Amount": fmt_usd(cash)},
                {"Account": "Demonstration & Accessibility Equipment", "Side": "Asset", "Amount": fmt_usd(equip)},
                {"Account": "Total Assets", "Side": "Asset", "Amount": fmt_usd(total_assets)},
                {"Account": "Simulated Debt", "Side": "Liability", "Amount": fmt_usd(debt)},
                {"Account": "Owner Contribution", "Side": "Equity", "Amount": fmt_usd(eq)},
                {"Account": "Retained Earnings (incl. -$500 pre-opening)", "Side": "Equity", "Amount": fmt_usd(re)},
                {"Account": "Total Liabilities + Equity", "Side": "Liability/Equity", "Amount": fmt_usd(total_liab_eq)},
            ]
        )
        st.dataframe(bal_df, use_container_width=True, hide_index=True)

    with col_b:
        st.markdown("#### Required Disruption Scenario (`NUR-2`)")
        st.warning(
            "**Venue Disruption Check:** Venue availability falls by **20%** (`60 -> 48` seats). "
            "Test how adding accessible delivery affects capacity, average cost $A(s)$, and monthly profit without exceeding budget."
        )
        st.markdown("#### Individual Mastery Check Prompt")
        st.write(
            "Explain the difference between total cost $C(60) = \$1,000$ and average cost $A(60) = \$16.67\text{/seat}$ (with units), "
            "and explain what happens to $A(s)$ near $s = 0$ and why $s = 0$ is excluded."
        )

# ===========================================================================
# TAB 2: INPUTS & FUNDING
# ===========================================================================
with tabs[1]:
    st.subheader("Editable Business Parameters, Funding & Cost Lines")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Team & Offering Controls**")
        state["team_id"] = st.text_input("Team ID", value=state["team_id"])
        new_price = st.number_input(
            "Base Price per Workshop Seat ($)",
            min_value=0.0,
            value=float(state["inputs"]["base_price"]),
            step=1.0,
        )
        state["inputs"]["base_price"] = str(d(new_price))
        state["inputs"]["D0"] = st.number_input(
            "Baseline Requested Demand D0 (seats/mo)",
            min_value=0,
            value=int(state["inputs"]["D0"]),
            step=5,
        )
        state["inputs"]["no_show_rate"] = st.slider(
            "No-Show Rate (0.00 to 1.00)",
            min_value=0.0,
            max_value=1.0,
            value=float(state["inputs"]["no_show_rate"]),
            step=0.05,
        )

    with c2:
        st.markdown("**Resource & Capacity Inputs**")
        state["inputs"]["staff_hours"] = st.number_input(
            "Educator Staff Hours / Month",
            min_value=0.0,
            value=float(state["inputs"]["staff_hours"]),
            step=2.0,
        )
        state["inputs"]["hours_per_unit"] = st.number_input(
            "Hours per Workshop Seat",
            min_value=0.1,
            value=float(state["inputs"]["hours_per_unit"]),
            step=0.1,
        )
        state["inputs"]["venue_seats"] = st.number_input(
            "Venue Seats / Month",
            min_value=0,
            value=int(state["inputs"]["venue_seats"]),
            step=5,
        )
        st.metric(
            "Resulting Monthly Seat Capacity",
            f"{compute_nur_capacity(state['inputs']['staff_hours'], state['inputs']['hours_per_unit'], state['inputs']['venue_seats'])} seats",
        )

    with c3:
        st.markdown("**Editable Cost Lines (USD)**")
        for k, val in state["cost_lines"]["variable"].items():
            updated = st.number_input(
                f"Variable: {k} ($/attended seat)",
                min_value=0.0,
                value=float(val),
                step=0.5,
                key=f"var_{k}",
            )
            state["cost_lines"]["variable"][k] = str(d(updated))

        for k, val in state["cost_lines"]["fixed"].items():
            updated = st.number_input(
                f"Fixed: {k} ($/month)",
                min_value=0.0,
                value=float(val),
                step=25.0,
                key=f"fix_{k}",
            )
            state["cost_lines"]["fixed"][k] = str(d(updated))

    var_sum = sum((d(v) for v in state["cost_lines"]["variable"].values()), Decimal("0.00"))
    fix_sum = sum((d(v) for v in state["cost_lines"]["fixed"].values()), Decimal("0.00"))
    st.success(f"Current Unit Variable Cost $v = {fmt_usd(var_sum)}$/seat | Current Monthly Fixed Cost $F = {fmt_usd(fix_sum)}$/month")

# ===========================================================================
# TAB 3: PRECALCULUS MATH SKILLS & CHALLENGE LEVELS
# ===========================================================================
with tabs[2]:
    st.subheader("Math Skills & Challenge Level Panel — Precalculus")
    lvl_col1, lvl_col2 = st.columns([1, 2])
    with lvl_col1:
        selected_level = st.radio(
            "Challenge Level (requires teacher approval to change):",
            ["Foundation", "Applied", "Advanced"],
            index=["Foundation", "Applied", "Advanced"].index(state["selected_level"]),
        )
        if selected_level != state["selected_level"]:
            st.warning(
                f"Level preview changed from {state['selected_level']} to {selected_level}. "
                "Confirm teacher approval before saving."
            )
            if st.button("Confirm Teacher Approval & Save Level"):
                state["selected_level"] = selected_level
                st.rerun()

    p0 = float(state["inputs"]["base_price"])
    d0 = float(state["inputs"]["D0"])
    v_unit = float(sum((d(v) for v in state["cost_lines"]["variable"].values()), Decimal("0.00")))
    f_cost = float(sum((d(v) for v in state["cost_lines"]["fixed"].values()), Decimal("0.00")))
    cap = compute_nur_capacity(
        state["inputs"]["staff_hours"],
        state["inputs"]["hours_per_unit"],
        state["inputs"]["venue_seats"],
    )

    with lvl_col2:
        if selected_level == "Foundation":
            st.markdown(
                f"""
                **Skill:** Rational Average Cost Function & Asymptotic Behavior (`Foundation`)
                * **Equation:** $A(s) = \frac{{C(s)}}{{s}} = \frac{{{f_cost:.0f}}}{{s}} + {v_unit:.2f}$
                * **Practical Domain:** $0 < s \le {cap}$ attended seats ($s = 0$ is excluded / undefined).
                * **Asymptotes:** Vertical asymptote at $s = 0$ (fixed cost spread over near-zero seats); horizontal asymptote at $y = {v_unit:.2f}$ (unit variable cost floor).
                * **Interpretation Prompt:** What happens to $A(s)$ as $s \to 0^+$, and why can average cost never drop below $\${v_unit:.2f}$/seat?
                """
            )
        elif selected_level == "Applied":
            st.markdown(
                f"""
                **Skill:** Function Composition & Piecewise Capacity Domain (`Applied`)
                * **Demand Function:** $q(p) = \max\left(0,\; {2*d0:.0f} - \frac{{{d0:.0f}}}{{{p0:.2f}}}p\right)$ on $0 \le p \le {2*p0:.2f}$
                * **Constrained Sales Composition:** $s(p) = \min({cap},\; q(p))$
                * **Composed Revenue, Cost & Profit:** $R(p) = p \cdot s(p)$, $C(s(p)) = {f_cost:.0f} + {v_unit:.2f} \cdot s(p)$, $P(p) = R(p) - C(s(p))$
                * **Interpretation Prompt:** Where does the capacity breakpoint occur, and how do continuous curves differ from integer seat sales?
                """
            )
        else:
            st.markdown(
                f"""
                **Skill:** Periodic Seasonal Demand Modeling with Capacity Clipping (`Advanced`)
                * **Seasonal Model (Assumed Trig Extension):** $D(t) = {d0:.0f}\left(1 + 0.20\sin\left(\frac{{2\pi(t-1)}}{{12}}\right)\right)$ for month index $t = 1\dots 12$
                * **Properties:** Period $= 12$ months; peak at $t = 4$ ($1.2 D_0 = {1.2*d0:.1f}$ seats); minimum at $t = 10$ ($0.8 D_0 = {0.8*d0:.1f}$ seats); realized sales clipped at capacity $= {cap}$ seats.
                * **Interpretation Prompt:** In which months does capacity clip seasonal demand, and why must continuous model outputs be distinguished from integer ledger transactions?
                """
            )

    if selected_level == "Foundation":
        df_math = average_cost_series(f_cost, v_unit, cap)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df_math["attended_seats_s"],
                y=df_math["average_cost_A"],
                mode="lines+markers",
                name="Average Cost A(s) ($/seat)",
            )
        )
        fig.add_hline(
            y=v_unit,
            line_dash="dash",
            annotation_text=f"Horizontal Asymptote y = ${v_unit:.2f}",
        )
        fig.update_layout(
            title=f"Average Cost Curve A(s) on 1 <= s <= {cap} (s=0 Undefined)",
            xaxis_title="Attended Workshop Seats (s)",
            yaxis_title="Average Cost ($ / seat)",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_math, use_container_width=True, hide_index=True)

    elif selected_level == "Applied":
        df_math, bp = composed_price_series(d0, p0, f_cost, v_unit, cap)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df_math["price_p"],
                y=df_math["continuous_revenue_R"],
                mode="lines",
                name="Continuous Revenue R(p) ($)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df_math["price_p"],
                y=df_math["continuous_cost_C"],
                mode="lines",
                line=dict(dash="dot"),
                name="Continuous Cost C(s(p)) ($)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df_math["price_p"],
                y=df_math["continuous_profit_P"],
                mode="lines",
                name="Continuous Profit P(p) ($)",
            )
        )
        fig.add_hline(y=0, line_dash="dash", annotation_text="Zero Profit Line ($0)")
        if bp is not None:
            fig.add_vline(
                x=bp,
                line_dash="dashdot",
                annotation_text=f"Capacity Breakpoint p = ${bp:.2f}",
            )
        fig.update_layout(
            title="Composed Revenue, Cost & Profit vs. Seat Price p (Continuous Projection)",
            xaxis_title="Workshop Seat Price p ($)",
            yaxis_title="Monthly USD ($)",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_math, use_container_width=True, hide_index=True)

    else:
        df_math = seasonal_trig_series(d0, cap)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df_math["month_t"],
                y=df_math["modeled_demand_D_t"],
                mode="lines+markers",
                name="Assumed Seasonal Demand D(t) (seats)",
            )
        )
        fig.add_trace(
            go.Bar(
                x=df_math["month_t"],
                y=df_math["integer_realized_sales"],
                name="Integer Realized Sales (clipped at capacity)",
                opacity=0.65,
            )
        )
        fig.add_hline(
            y=cap,
            line_dash="dash",
            annotation_text=f"Monthly Capacity Limit ({cap} seats)",
        )
        fig.update_layout(
            title="Seasonal Demand Model D(t) vs. Capacity-Clipped Realized Sales (Assumed Seasonality)",
            xaxis_title="Month Index t (1 to 12)",
            yaxis_title="Workshop Seats",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_math, use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Math Table CSV (with Assumptions)",
        data=df_math.to_csv(index=False),
        file_name=f"nur2_{selected_level.lower()}_math_v{state['state_version']}.csv",
        mime="text/csv",
    )

# ===========================================================================
# TAB 4: LEDGER & FIXTURE TESTS
# ===========================================================================
with tabs[3]:
    st.subheader("Deterministic Simulation Ledger & Acceptance Fixture Replay")

    col_run, col_fix = st.columns(2)

    with col_run:
        st.markdown("#### Advance One Simulation Period (Normal Mode)")
        run_id_in = st.text_input("Unique Run ID", value=f"RUN-{len(state['ledger']) + 1:03d}")
        sim_date_in = st.text_input("Simulation Date (YYYY-MM-DD)", value="2027-01-31")
        req_in = st.number_input("Requested Workshop Seats", min_value=0, value=int(state["inputs"]["D0"]), step=1)
        ad_in = st.number_input("Approved Own-Marketing Expense ($)", min_value=0.0, value=0.0, step=25.0)
        loan_in = st.number_input("New Loan Proceeds ($ — Cash/Debt only, NOT Revenue)", min_value=0.0, value=0.0, step=100.0)

        if st.button("Approve & Advance Simulation Once"):
            ok, msg = execute_ledger_step(
                state=state,
                run_id=run_id_in,
                sim_date=sim_date_in,
                requested=int(req_in),
                ad_cost=d(ad_in),
                loan_cash=d(loan_in),
                mode_label="Normal Mode",
            )
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    with col_fix:
        st.markdown("#### Fixture-Test Mode (`sample_data/monthly_fixture.csv`)")
        st.warning(
            "Fixture Mode resets the business to opening state ($4,000 cash) and replays `monthly_fixture.csv` "
            "using explicit `capacity_override` values to verify ledger math."
        )
        if st.button("Reset & Replay NUR-2 3-Month Fixture"):
            fresh = build_default_state()
            fresh["team_id"] = state["team_id"]
            fresh["selected_level"] = state["selected_level"]
            fixture_rows = [
                ("2027-01-31", 80, 60, Decimal("0.00"), "FIX-2027-01"),
                ("2027-02-28", 88, 60, Decimal("100.00"), "FIX-2027-02"),
                ("2027-03-31", 72, 45, Decimal("0.00"), "FIX-2027-03"),
            ]
            for dt_str, req_v, cap_ov, ad_v, r_id in fixture_rows:
                execute_ledger_step(
                    state=fresh,
                    run_id=r_id,
                    sim_date=dt_str,
                    requested=req_v,
                    ad_cost=ad_v,
                    capacity_override=cap_ov,
                    mode_label="Fixture Mode (capacity_override)",
                )
            st.session_state.venture_state = fresh
            st.rerun()

    st.markdown("#### Event Ledger (Actual Simulated Transactions)")
    if state["ledger"]:
        ledger_df = pd.DataFrame(state["ledger"])
        st.dataframe(ledger_df, use_container_width=True, hide_index=True)
        st.download_button(
            label="Export Ledger CSV",
            data=ledger_df.to_csv(index=False),
            file_name=f"{state['team_id']}_ledger_v{state['state_version']}.csv",
            mime="text/csv",
        )
    else:
        st.info("No simulated periods committed yet. Run a period or replay the fixture above.")

# ===========================================================================
# TAB 5: SNAPSHOT SAVE / RESTORE & AI HANDOFF
# ===========================================================================
with tabs[4]:
    st.subheader("Durable Snapshot Save / Restore & Manual AI Handoff")
    s1, s2 = st.columns(2)

    with s1:
        st.markdown("#### Export Current Snapshot JSON")
        snapshot_json = json.dumps(state, indent=2)
        st.download_button(
            label=f"Download Snapshot JSON ({state['snapshot_id']})",
            data=snapshot_json,
            file_name=f"{state['team_id']}_{state['snapshot_id']}.json",
            mime="application/json",
        )
        st.code(snapshot_json[:1200] + ("\n..." if len(snapshot_json) > 1200 else ""), language="json")

    with s2:
        st.markdown("#### Restore Snapshot JSON (Validates `team_id` & Schema)")
        uploaded_snap = st.file_uploader("Upload saved snapshot JSON", type=["json"], key="snap_upload")
        if uploaded_snap is not None:
            raw_txt = uploaded_snap.read().decode("utf-8")
            if st.button("Restore Uploaded Snapshot"):
                ok, msg, restored = validate_and_import_snapshot(raw_txt, state["team_id"])
                if ok and restored is not None:
                    st.session_state.venture_state = restored
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        st.markdown("#### Import AI Specialist Recommendation JSON (Stale Version Guard)")
        rec_text = st.text_area(
            "Paste structured recommendation JSON from Finance / Operations / Marketing / Reviewer:",
            height=130,
            placeholder='{"role": "Finance", "team_id": "TEAM-NUR2", "snapshot_id": "snap-v1", "state_version": 1, "question": "...", "recommendation": "...", "approval_status": "pending"}',
        )
        if st.button("Validate & Queue Recommendation"):
            ok, msg, rec_obj = validate_recommendation_import(rec_text, state)
            if ok and rec_obj is not None:
                state["imported_recommendations"].append(rec_obj)
                st.success(msg)
            else:
                st.error(msg)
