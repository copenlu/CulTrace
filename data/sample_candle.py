import ast

import pandas as pd


COUNTRY_LIST = [
    "China", "Greece", "Indonesia", "Iran",
    "South Korea", "Spain", "United States",
    "Nepal", "Brazil", "Peru"
]

MAX_PER_FACET = 40


def filter_by_concept_words(data: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where no concept can be substituted into the assertion as [MASK]."""
    def row_passes(row) -> bool:
        assertion = str(row["assertion"]).lower()
        try:
            concept_list = ast.literal_eval(str(row["concepts"]))
            if len(concept_list) == 1:
                for c in concept_list:
                    if "[MASK]" in assertion.replace(str(c).lower(), "[MASK]"):
                        return True
        except (ValueError, SyntaxError):
            return False
        return "[MASK]" in assertion.replace(str(row["concept"]).lower(), "[MASK]")
        # return False

    mask = data.apply(row_passes, axis=1)
    dropped = (~mask).sum()
    print(f"Dropped {dropped} rows where no concept can be masked ({len(data) - dropped} remaining)")
    return data[mask]


def sample_country(country_data: pd.DataFrame, max_per_facet: int = MAX_PER_FACET, random_state: int = 42) -> pd.DataFrame:
    """
    Sample up to max_per_facet rows per facet.
    Unused quota from under-full facets is redistributed to facets with remaining rows.
    """
    facets = country_data["facet"].unique()

    first_pass: dict[str, pd.DataFrame] = {}
    unused_quota = 0

    for facet in facets:
        facet_data = country_data[country_data["facet"] == facet]
        take = min(max_per_facet, len(facet_data))
        first_pass[facet] = facet_data.sample(n=take, random_state=random_state)
        unused_quota += max_per_facet - take

    sampled = pd.concat(first_pass.values())

    # Redistribute unused quota from facets that still have unsampled rows
    if unused_quota > 0:
        extra_parts = []
        for facet in facets:
            facet_data = country_data[country_data["facet"] == facet]
            already_idx = first_pass[facet].index
            leftover = facet_data[~facet_data.index.isin(already_idx)]
            if len(leftover) > 0:
                extra_parts.append(leftover)

        if extra_parts:
            extra_pool = pd.concat(extra_parts)
            take_extra = min(unused_quota, len(extra_pool))
            extra = extra_pool.sample(n=take_extra, random_state=random_state)
            sampled = pd.concat([sampled, extra])

    return sampled


def sample_all_countries(
    data: pd.DataFrame,
    country_list: list[str] = COUNTRY_LIST,
    max_per_facet: int = MAX_PER_FACET,
    random_state: int = 42,
) -> pd.DataFrame:
    results = []
    for country in country_list:
        country_data = data[(data["subject"] == country) & data["concepts"].notna() & (data["concepts"].str.strip() != "")]
        if country_data.empty:
            print(f"{country}: no data found, skipping")
            continue
        sampled = sample_country(country_data, max_per_facet=max_per_facet, random_state=random_state)
        facet_counts = dict(sampled.groupby("facet").size())
        print(f"{country}: {len(sampled)} rows — {facet_counts}")
        results.append(sampled)

    return pd.concat(results).reset_index(drop=True)


if __name__ == "__main__":
    data = pd.read_csv("./candle_kg_filtered_1.csv")
    print(f"Loaded {len(data)} rows, {data['subject'].nunique()} unique subjects\n")

    data = filter_by_concept_words(data)

    sampled = sample_all_countries(data)

    output_path = "./candle_kg_0608.csv"
    sampled.to_csv(output_path, index=False)
    print(f"\nSaved {len(sampled)} rows → {output_path}")


