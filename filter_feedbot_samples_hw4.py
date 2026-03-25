"""
filter_feedbot_samples_hw4.py
------------------------------
Filters a Pawtograder CSV export for Assignment 4 to find representative
FeedBot examples for the evaluation report (Action Item 4).

How hw4 differs from hw2/hw3:
  - Has a new category: INSTRUCTOR_TEST_FAILURE ("Tests passed: X / Y")
    These are instructor-written tests run against the student's implementation.
    This is Prof. Bell's highest-value case: hints are personalized per student.
  - Has two new SKIP patterns: "Build failed" and "tests failed to compile"
  - Different columns: has 'id' and 'part' instead of 'is_active', 'title', 'profile_id'

Categories:
  INSTRUCTOR_TEST_FAILURE: Instructor tests ran against student's implementation
                           and failed. Most interesting — personalized per student.
  INCORRECT_TEST:          Student's own test broke when run against correct impl.
  UNDETECTED_FAULT:        Student missed an injected bug. Only interesting when
                           hint bullets are actually shown (not hidden).
  SKIP:                    Dependencies not met, build failed, or compile error.

Sampling strategy (per Prof. Bell's guidance):
  - ~50/50 split: INSTRUCTOR_TEST_FAILURE vs (INCORRECT_TEST + UNDETECTED_FAULT)
  - Ranks errors by frequency within each category to surface the most common issues
  - Deduplicates on output text so identical FeedBot messages aren't repeated
  - --diverse flag spreads samples across different test part names

Requirements:
  pip install pandas

Usage:
  python filter_feedbot_samples_hw4.py hw4.csv
  python filter_feedbot_samples_hw4.py hw4.csv --out hw4_samples.csv
  python filter_feedbot_samples_hw4.py hw4.csv --diverse --out hw4_samples.csv
  python filter_feedbot_samples_hw4.py hw4.csv --samples-per-type 4 --top-errors 10 --out hw4_samples.csv

Flags:
  --samples-per-type  Rows per category (default: 4 → ~12 total across 3 categories)
  --top-errors        How many top errors to prioritize per category (default: 10)
  --diverse           Spread samples across different test part names
  --max-per-test-name Max rows per test part name when --diverse is on (default: 2)
  --out               Output CSV path. If omitted, prints to terminal.
"""

import re
import argparse
import pandas as pd


# ── Step 1: Classify rows ──────────────────────────────────────────────────────

def classify_row(output: str) -> str:
    """
    Assign a category to a row based on its output text.

    INSTRUCTOR_TEST_FAILURE: Instructor tests ran against student's implementation
                             and some failed ("Tests passed: X / Y").
                             NEW in hw4 — not present in hw2/hw3.
    INCORRECT_TEST:          Student's own test broke when run against correct impl.
    UNDETECTED_FAULT:        Student missed an injected bug (mutation testing).
                             Only interesting when hint bullets are actually shown.
    SKIP:                    Nothing useful to report — dependencies not met,
                             build failed, or student tests failed to compile.
    """
    if "Tests passed:" in output:
        return "INSTRUCTOR_TEST_FAILURE"
    if "incorrect tests" in output:
        return "INCORRECT_TEST"
    if "Faults detected:" in output:
        return "UNDETECTED_FAULT"
    # All remaining patterns: dependencies not met, build failed, compile error
    return "SKIP"


# ── Step 2: Extract the rankable "error unit" from each row ────────────────────

def extract_fault_codes(output: str) -> list:
    """
    Pull fault code identifiers like 'T1_NoSaveRecipe' from
    undetected-fault hint lines.

    Hint lines look like:
      - T1_NoSaveRecipe: Your test suite did not detect that...
    """
    fault_codes = []
    for line in output.split('\n'):
        match = re.match(r'\s*- ([A-Z][A-Z0-9]+_[A-Za-z0-9]+):', line.strip())
        if match:
            fault_codes.append(match.group(1))
    return fault_codes


def extract_broken_test_names(output: str) -> list:
    """
    Pull the names of broken tests from INCORRECT_TEST rows.

    Broken test lines look like:
      ❌ exportRecipe.exact format: titles and content are not escaped
    """
    broken_tests = []
    for line in output.split('\n'):
        line = line.strip()
        if '❌' in line and 'incorrect tests' not in line:
            name = re.sub(r'^[\*\s]*❌\s*', '', line).strip()
            if name:
                broken_tests.append(name)
    return broken_tests


def extract_failing_instructor_tests(output: str) -> list:
    """
    Pull the names of failing instructor tests from INSTRUCTOR_TEST_FAILURE rows.

    Failing test lines look like:
      * ❌ findByIngredient.matches ingredients in VagueIngredient names

    Note: many instructor failure rows don't show individual test details
    (they just say "X additional failing tests not shown"). For those rows,
    we fall back to the 'name' column as the ranking unit — handled in
    get_top_errors() below.
    """
    failing_tests = []
    for line in output.split('\n'):
        line = line.strip()
        if '❌' in line:
            name = re.sub(r'^[\*\s]*❌\s*', '', line).strip()
            if name:
                failing_tests.append(name)
    return failing_tests


# ── Step 3: Rank errors by frequency ──────────────────────────────────────────

def get_top_errors(df: pd.DataFrame, category: str, top_n: int) -> list:
    """
    Return the top_n most frequently occurring error identifiers
    for a given category across the whole CSV.

    INSTRUCTOR_TEST_FAILURE: rank by 'name' column (test part name), since
                             most rows don't have individual ❌ test details shown.
    INCORRECT_TEST:          rank by broken test name extracted from ❌ lines.
    UNDETECTED_FAULT:        rank by fault code (e.g. 'T1_NoSaveRecipe').
    """
    subset = df[df["category"] == category].copy()

    if category == "INSTRUCTOR_TEST_FAILURE":
        # Only rank rows that have visible ❌ test details — rows that just say
        # "X additional failing tests not shown" are excluded from the sample
        # entirely, so we only rank what we'll actually sample from.
        subset = subset[subset["output"].str.contains("❌", na=False)]
        subset["error_keys"] = subset["output"].apply(extract_failing_instructor_tests)
        exploded = subset.explode("error_keys").dropna(subset=["error_keys"])
        exploded = exploded[exploded["error_keys"].str.len() > 0]
        top_errors = exploded["error_keys"].value_counts().head(top_n).index.tolist()
        return top_errors

    if category == "UNDETECTED_FAULT":
        subset["error_keys"] = subset["output"].apply(extract_fault_codes)
    else:  # INCORRECT_TEST
        subset["error_keys"] = subset["output"].apply(extract_broken_test_names)

    exploded = subset.explode("error_keys").dropna(subset=["error_keys"])
    exploded = exploded[exploded["error_keys"].str.len() > 0]
    top_errors = exploded["error_keys"].value_counts().head(top_n).index.tolist()
    return top_errors


# ── Step 4: Apply diversity cap ───────────────────────────────────────────────

def apply_diversity_cap(pool: pd.DataFrame, max_per_name: int) -> pd.DataFrame:
    """
    Limit how many rows share the same 'name' value (the test part name).

    Uses cumcount() rather than groupby().apply() because groupby().apply()
    silently drops the grouping column from the result.

    Runs AFTER sorting by top-error status, so truncated groups keep
    their most relevant rows first.
    """
    pool = pool.copy()
    pool["_name_rank"] = pool.groupby("name").cumcount()
    return pool[pool["_name_rank"] < max_per_name].drop(columns=["_name_rank"])


# ── Step 5: Sample rows for a given category ──────────────────────────────────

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
    match the top_errors.

    For UNDETECTED_FAULT: only keep rows where hint bullets are actually
    shown (not just "X hints hidden"), since hidden-hint rows are the
    less interesting "same message for everyone" case.

    Deduplicates on output text so identical FeedBot messages aren't repeated.
    """
    pool = df[df["category"] == category].copy()

    if category == "UNDETECTED_FAULT":
        # Only keep rows with visible hint bullets
        pool["error_keys"] = pool["output"].apply(extract_fault_codes)
        pool = pool[pool["error_keys"].apply(len) > 0]
        has_top_error = pool["error_keys"].apply(
            lambda keys: any(k in top_errors for k in keys)
        )

    elif category == "INCORRECT_TEST":
        pool["error_keys"] = pool["output"].apply(extract_broken_test_names)
        has_top_error = pool["error_keys"].apply(
            lambda keys: any(k in top_errors for k in keys)
        )

    else:  # INSTRUCTOR_TEST_FAILURE
        # Exclude rows with no visible test details — these just say
        # "X additional failing tests not shown" and have nothing to report.
        pool = pool[pool["output"].str.contains("❌", na=False)]
        pool["error_keys"] = pool["output"].apply(extract_failing_instructor_tests)
        has_top_error = pool["error_keys"].apply(
            lambda keys: any(k in top_errors for k in keys)
        )

    # Deduplicate: don't show the same FeedBot message twice
    pool = pool.drop_duplicates(subset=["output"])

    # Sort so top-error rows come first (matters for the diversity cap)
    pool["_has_top_error"] = has_top_error.reindex(pool.index).fillna(False)
    pool = pool.sort_values("_has_top_error", ascending=False)

    if category == "INSTRUCTOR_TEST_FAILURE":
        # Always cap at 1 row per test part name for instructor failures —
        # findByIngredient has far more rows than other parts and would
        # otherwise dominate the sample even with --diverse on.
        pool = apply_diversity_cap(pool, max_per_name=1)
    elif diverse:
        pool = apply_diversity_cap(pool, max_per_name)

    top_pool  = pool[pool["_has_top_error"]]
    rest_pool = pool[~pool["_has_top_error"]]

    n_from_top  = min(n_samples, len(top_pool))
    n_from_rest = max(0, n_samples - n_from_top)

    chosen = pd.concat([
        top_pool.sample(n_from_top, random_state=42),
        rest_pool.sample(min(n_from_rest, len(rest_pool)), random_state=42),
    ])

    chosen = chosen.head(n_samples).drop(columns=["_has_top_error", "error_keys"])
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
    Load the CSV, classify rows, compute top errors, sample each category,
    and return a clean DataFrame with all original columns verbatim.
    """
    print(f"Loading {csv_path} ...")
    df = pd.read_csv(csv_path)
    df["category"] = df["output"].apply(classify_row)

    print(f"\nTotal rows: {len(df):,}")
    print("Category breakdown:")
    for cat, count in df["category"].value_counts().items():
        print(f"  {cat}: {count:,}")

    if diverse:
        print(f"\n--diverse is ON: capping at {max_per_name} row(s) per test part name")

    # Rank top errors in each kept category
    top_instructor = get_top_errors(df, "INSTRUCTOR_TEST_FAILURE", top_n)
    top_incorrect  = get_top_errors(df, "INCORRECT_TEST", top_n)
    top_undetected = get_top_errors(df, "UNDETECTED_FAULT", top_n)

    print(f"\nTop {top_n} failing instructor tests (INSTRUCTOR_TEST_FAILURE):")
    for i, name in enumerate(top_instructor, 1):
        print(f"  {i:2}. {name}")

    print(f"\nTop {top_n} broken tests (INCORRECT_TEST):")
    for i, name in enumerate(top_incorrect, 1):
        print(f"  {i:2}. {name}")

    print(f"\nTop {top_n} fault codes (UNDETECTED_FAULT):")
    for i, code in enumerate(top_undetected, 1):
        print(f"  {i:2}. {code}")

    # Sample each category
    instructor_rows  = sample_category(df, "INSTRUCTOR_TEST_FAILURE", top_instructor, samples_per_type, diverse, max_per_name)
    incorrect_rows   = sample_category(df, "INCORRECT_TEST",          top_incorrect,  samples_per_type, diverse, max_per_name)
    undetected_rows  = sample_category(df, "UNDETECTED_FAULT",        top_undetected, samples_per_type, diverse, max_per_name)

    result = pd.concat([instructor_rows, incorrect_rows, undetected_rows], ignore_index=True)

    print(f"\nSelected {len(result)} rows total:")
    print(f"  {len(instructor_rows)} instructor test failures")
    print(f"  {len(incorrect_rows)} incorrect tests")
    print(f"  {len(undetected_rows)} undetected faults")

    if diverse:
        print("\nTest part name distribution in final sample:")
        for name, count in result["name"].value_counts().items():
            print(f"  {count}x  {name}")

    # Drop internal working column; return all original CSV columns verbatim
    result = result.drop(columns=["category"])
    return result


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Filter a Pawtograder hw4 CSV for FeedBot evaluation report samples."
    )
    parser.add_argument(
        "csv_path",
        help="Path to the Pawtograder CSV export (e.g. hw4.csv)"
    )
    parser.add_argument(
        "--samples-per-type",
        type=int,
        default=4,
        help="Rows per category (default: 4 → ~12 total across 3 categories)"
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
        help="Output CSV path. If omitted, prints to terminal."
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