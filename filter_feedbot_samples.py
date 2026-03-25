"""
filter_feedbot_samples.py
--------------------------
Filters a Pawtograder CSV export to find representative FeedBot examples
for the evaluation report (Action Item 4).

What this script does:
  1. Classifies every row into one of three categories:
       - INCORRECT_TEST:      student's own test is broken
       - UNDETECTED_FAULT:    student missed an injected bug ("fault")
       - SKIP:                dependencies not met — always excluded

  2. Within each kept category, ranks errors by frequency:
       - INCORRECT_TEST rows  → ranked by which broken test name appears most
       - UNDETECTED_FAULT rows → ranked by which fault code (e.g. SC1_...) appears most

  3. Samples proportionally from the top-N most frequent errors,
     so the report reflects the errors students actually struggled with most.

  4. Optionally enforces diversity across test part names (--diverse) so the
     report isn't dominated by a single test like "Test Recipe.scale()".

Professor Bell's guidance:
  - ~50/50 split between INCORRECT_TEST and UNDETECTED_FAULT
  - INCORRECT_TEST is highest value: hints are personalized per student
  - UNDETECTED_FAULT is interesting only when hints are *shown* (not hidden)
  - Avoid generic "same hint for everyone" rows

Usage:
  python filter_feedbot_samples.py hw2.csv
  python filter_feedbot_samples.py hw2.csv --samples-per-type 7 --top-errors 10 --out hw2_samples.csv
  python filter_feedbot_samples.py hw2.csv --diverse --max-per-test-name 2 --out hw2_samples.csv

Flags:
  --diverse           Spread samples across different test part names (e.g. one
                      row from "Test Recipe.scale()", one from "Test Recipe.convert()",
                      etc.) so the report isn't dominated by a single test.
  --max-per-test-name How many rows per unique 'name' value when --diverse is on.
                      Default: 2. Lower = more variety; higher = closer to default.

Output:
  A CSV with at least 10 rows total, ready to paste into the evaluation report.
"""

import re
import argparse
import pandas as pd


# ── Step 1: Classify rows ──────────────────────────────────────────────────────

def classify_row(output: str) -> str:
    """
    Assign a category to a row based on its output text.

    INCORRECT_TEST:   Student's own test broke when run against a correct
                      implementation. FeedBot hints are personalized.
    UNDETECTED_FAULT: Student's tests ran fine but missed an injected bug.
                      FeedBot hints are only useful when actually shown.
    SKIP:             Dependencies not met — grader skipped this part entirely.
                      These rows have no FeedBot output worth reporting.
    """
    if "incorrect tests" in output:
        return "INCORRECT_TEST"
    if "not graded because the following dependencies" in output:
        return "SKIP"
    if "Faults detected:" in output:
        return "UNDETECTED_FAULT"
    return "SKIP"


# ── Step 2: Extract the rankable "error unit" from each row ────────────────────

def extract_fault_codes(output: str) -> list:
    """
    Pull fault code identifiers like 'SC1_ScalesVagueIngredients' from
    undetected-fault hint lines.

    Hint lines look like:
      - SC1_ScalesVagueIngredients: Your test suite did not detect that...

    Note: pandas converts the CSV's escaped newlines into real newline
    characters when loading, so we split on a real newline '\n'.
    """
    fault_codes = []
    for line in output.split('\n'):
        match = re.match(r'\s*- ([A-Z][A-Z0-9]+_[A-Za-z0-9]+):', line.strip())
        if match:
            fault_codes.append(match.group(1))
    return fault_codes


def extract_broken_test_names(output: str) -> list:
    """
    Pull the names of broken tests from incorrect-test rows.

    Broken test lines look like:
      ❌ convert(Quantity, Unit).should return same quantity when...

    Again, we split on a real newline '\n' because pandas converts
    escaped newlines when loading the CSV.
    """
    broken_tests = []
    for line in output.split('\n'):
        line = line.strip()
        if line.startswith('❌'):
            test_name = line[1:].strip()  # remove ❌ and whitespace
            if test_name:
                broken_tests.append(test_name)
    return broken_tests


# ── Step 3: Rank errors by frequency ──────────────────────────────────────────

def get_top_errors(df: pd.DataFrame, category: str, top_n: int) -> list:
    """
    Return the top_n most frequently occurring error identifiers
    for a given category.

    For UNDETECTED_FAULT: rank by fault code (e.g. 'ST3_WrongRulePriority')
    For INCORRECT_TEST:   rank by broken test name
    """
    subset = df[df["category"] == category].copy()

    if category == "UNDETECTED_FAULT":
        subset["error_keys"] = subset["output"].apply(extract_fault_codes)
    else:  # INCORRECT_TEST
        subset["error_keys"] = subset["output"].apply(extract_broken_test_names)

    # Explode so each error key is its own row, then count occurrences
    exploded = subset.explode("error_keys").dropna(subset=["error_keys"])
    exploded = exploded[exploded["error_keys"].str.len() > 0]

    top_errors = exploded["error_keys"].value_counts().head(top_n).index.tolist()
    return top_errors


# ── Step 4: Apply diversity cap ───────────────────────────────────────────────

def apply_diversity_cap(pool: pd.DataFrame, max_per_name: int) -> pd.DataFrame:
    """
    Limit how many rows share the same 'name' value (the test part name,
    e.g. "Test Recipe.scale()").

    Without this, the most common test part dominates the sample even after
    deduplication on output text, because many students can produce different
    output text for the same broken test.

    Strategy: rank rows within each name group using cumcount(), then keep
    only those ranked below max_per_name. We use cumcount() rather than
    groupby().apply() because groupby().apply() silently drops the grouping
    column ('name') from the result.

    This runs AFTER sorting by top-error status, so when a name group gets
    truncated, the rows kept are the most relevant ones (top-error rows first).
    """
    # cumcount() assigns 0, 1, 2, ... within each 'name' group, in current row order.
    # The pool is already sorted so top-error rows come first within each group.
    pool = pool.copy()
    pool["_name_rank"] = pool.groupby("name").cumcount()
    return pool[pool["_name_rank"] < max_per_name].drop(columns=["_name_rank"])


# ── Step 5: Sample rows that contain a top error ──────────────────────────────

def sample_category(
    df: pd.DataFrame,
    category: str,
    top_errors: list,
    n_samples: int,
    diverse: bool,
    max_per_name: int,
) -> pd.DataFrame:
    """
    Pull n_samples rows from the given category, prioritizing rows that
    contain one of the top_errors.

    For UNDETECTED_FAULT, we also require that at least one hint bullet
    is actually shown (not just the "X hints hidden" message), because
    hidden-hint rows are the less interesting "everyone got the same
    generic message" case.

    We deduplicate on the full output text so we don't include the exact
    same FeedBot message multiple times.

    If diverse=True, we additionally cap how many rows can share the same
    test part name, spreading the sample across different test parts.
    """
    pool = df[df["category"] == category].copy()

    # For undetected faults: only keep rows where hints are actually visible
    if category == "UNDETECTED_FAULT":
        pool["error_keys"] = pool["output"].apply(extract_fault_codes)
        pool = pool[pool["error_keys"].apply(len) > 0]  # must have shown hints
    else:
        pool["error_keys"] = pool["output"].apply(extract_broken_test_names)

    # Deduplicate: don't show the same FeedBot message twice
    pool = pool.drop_duplicates(subset=["output"])

    # Sort so top-error rows come first — this matters for the diversity cap,
    # which keeps the first max_per_name rows per name group. By sorting here,
    # "first" means "most relevant to the top errors".
    has_top_error = pool["error_keys"].apply(
        lambda keys: any(k in top_errors for k in keys)
    )
    pool["_has_top_error"] = has_top_error
    pool = pool.sort_values("_has_top_error", ascending=False)

    # Apply diversity cap before final sampling, if requested
    if diverse:
        pool = apply_diversity_cap(pool, max_per_name)

    # Split into top-error rows vs everything else and fill the sample
    top_pool  = pool[pool["_has_top_error"]]
    rest_pool = pool[~pool["_has_top_error"]]

    n_from_top  = min(n_samples, len(top_pool))
    n_from_rest = max(0, n_samples - n_from_top)

    chosen = pd.concat([
        top_pool.sample(n_from_top, random_state=42),
        rest_pool.sample(min(n_from_rest, len(rest_pool)), random_state=42),
    ])

    chosen = chosen.head(n_samples).drop(columns=["_has_top_error"])
    return chosen


# ── Step 6: Build the final report ────────────────────────────────────────────

def build_sample(
    csv_path: str,
    samples_per_type: int,
    top_n: int,
    diverse: bool,
    max_per_name: int,
) -> pd.DataFrame:
    """
    Load the CSV, classify rows, compute top errors, sample, and return
    a clean DataFrame ready to save as the evaluation report CSV.
    """
    print(f"Loading {csv_path} ...")
    df = pd.read_csv(csv_path)
    df["category"] = df["output"].apply(classify_row)

    # Print a summary so you know what you're working with
    print(f"\nTotal rows: {len(df):,}")
    print("Category breakdown:")
    for cat, count in df["category"].value_counts().items():
        print(f"  {cat}: {count:,}")

    if diverse:
        print(f"\n--diverse is ON: capping at {max_per_name} row(s) per test part name")

    # Rank the top errors in each kept category
    top_undetected = get_top_errors(df, "UNDETECTED_FAULT", top_n)
    top_incorrect  = get_top_errors(df, "INCORRECT_TEST", top_n)

    print(f"\nTop {top_n} fault codes (UNDETECTED_FAULT):")
    for i, code in enumerate(top_undetected, 1):
        print(f"  {i:2}. {code}")

    print(f"\nTop {top_n} broken tests (INCORRECT_TEST):")
    for i, name in enumerate(top_incorrect, 1):
        print(f"  {i:2}. {name}")

    # Sample each category, prioritizing top errors
    undetected_rows = sample_category(
        df, "UNDETECTED_FAULT", top_undetected, samples_per_type, diverse, max_per_name
    )
    incorrect_rows = sample_category(
        df, "INCORRECT_TEST", top_incorrect, samples_per_type, diverse, max_per_name
    )

    result = pd.concat([incorrect_rows, undetected_rows], ignore_index=True)

    print(f"\nSelected {len(result)} rows "
          f"({len(incorrect_rows)} incorrect_test, "
          f"{len(undetected_rows)} undetected faults)")

    if diverse:
        print("\nTest part name distribution in final sample:")
        for name, count in result["name"].value_counts().items():
            print(f"  {count}x  {name}")

    # Drop internal working columns; return all original CSV columns verbatim
    internal_cols = ["category", "error_keys"]
    result = result.drop(columns=[c for c in internal_cols if c in result.columns])
    return result


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Filter a Pawtograder CSV for FeedBot evaluation report samples."
    )
    parser.add_argument(
        "csv_path",
        help="Path to the Pawtograder CSV export (e.g. hw2.csv)"
    )
    parser.add_argument(
        "--samples-per-type",
        type=int,
        default=5,
        help="Rows to pull per category (default: 5 → 10 total)"
    )
    parser.add_argument(
        "--top-errors",
        type=int,
        default=10,
        help="How many top errors to prioritize within each category (default: 10)"
    )
    parser.add_argument(
        "--diverse",
        action="store_true",
        help="Spread samples across different test part names to avoid one test dominating"
    )
    parser.add_argument(
        "--max-per-test-name",
        type=int,
        default=2,
        help="Max rows per test part name when --diverse is on (default: 2)"
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output CSV path. If omitted, prints to terminal (pipeable to a file)."
    )
    args = parser.parse_args()

    result = build_sample(
        args.csv_path,
        args.samples_per_type,
        args.top_errors,
        args.diverse,
        args.max_per_test_name,
    )

    if args.out:
        result.to_csv(args.out, index=False)
        print(f"\nSaved to {args.out}")
    else:
        print("\n--- RESULTS ---\n")
        print(result.to_csv(index=False))


if __name__ == "__main__":
    main()