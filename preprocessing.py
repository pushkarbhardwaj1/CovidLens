from __future__ import annotations

import json
import argparse
from tqdm import tqdm
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

# DATA_FOLDER = Path(__file__).parent.resolve() / 'data'
PROJECT_FOLDER = Path(__file__).parent.resolve()
INPUT_DATA_FOLDER = PROJECT_FOLDER / 'input_data'
PROCESSED_DATA_FOLDER = PROJECT_FOLDER / 'processed_data'
AUDIT_DATA_FOLDER = PROCESSED_DATA_FOLDER / 'audit'
PROCESSED_MAIN_DATA_FOLDER = PROCESSED_DATA_FOLDER / 'main'
METADATA_FOLDER = PROCESSED_DATA_FOLDER / 'metadata'

DATE_MIN = pd.Timestamp("2020-01-04")
DATE_MAX = pd.Timestamp("2024-01-01")
MIN_ACTIVITY_DAYS = 730

def format_parent_metadata():
      with open(INPUT_DATA_FOLDER / "covid_metadata.json", "r", encoding='utf-8') as f:
            meta = json.load(f)
      meta1 = meta['fields']

      keys_to_rem ={'origins', 'origin', 'display', 'presentation'}

      for key in meta1.keys():
            meta1[key] = {k:v for k,v in meta1[key].items() if k not in keys_to_rem}

      with open(INPUT_DATA_FOLDER / "covid_metadata_fil.json", "w", encoding='utf-8') as f:
            json.dump(meta1, f)

@dataclass(slots=True)
class ProcessingResult:
      data: pd.DataFrame
      audit: dict[str, object]
      metadata: pd.DataFrame
      col_to_country: dict[str, list[str]]
      country_to_col: dict[str, list[str]]

def processor(df: pd.DataFrame, col_dir: Mapping[str, list[str]], new_to_cum: Mapping[str, str], pop_norm: Mapping[str, tuple[str, int]]) -> ProcessingResult:
      df = df.copy()
      audit: dict[str, object] = {"input_rows": len(df), "input_entities": int(df["country"].nunique(dropna=True))}
      idx_cols = [col for col in col_dir["idx_cols"] if col in df.columns]
      static_cols = [col for col in col_dir["static_cols"] if col in df.columns]
      integer_cols = set(col_dir["int_cols"])
      recoverable_new_cols = {new_col: cum_col for new_col, cum_col in new_to_cum.items() if new_col in df.columns and cum_col in df.columns}

      def _data_formatting(frame: pd.DataFrame) -> pd.DataFrame:
            frame = frame.copy()
            frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")

            invalid_dates = frame["date"].isna()
            audit["invalid_date_rows_count"] = int(invalid_dates.sum())
            frame = frame.loc[~invalid_dates].copy()

            in_bounds = frame["date"].between(DATE_MIN, DATE_MAX)
            audit["out_of_bounds_rows_count"] = int((~in_bounds).sum())
            frame = frame.loc[in_bounds].copy()

            duplicate_mask = frame.duplicated(["country", "date"], keep=False)
            audit["duplicate_country_date_rows"] = int(duplicate_mask.sum())
            if duplicate_mask.any():
                  raise ValueError("Duplicate country-date observations found.")

            return frame.sort_values(["country", "date"]).reset_index(drop=True)

      def _raw_metric_metadata(frame: pd.DataFrame) -> pd.DataFrame:
            metric_cols = [col for col in frame.columns if col not in {*idx_cols, "date"} and is_numeric_dtype(frame[col])]
            long = frame[["country", "date", *metric_cols]].melt(id_vars=["country", "date"], value_vars=metric_cols, var_name="metric", value_name="value")
            observed = long.loc[long["value"].notna()]
            metadata = (observed.groupby(["country", "metric"], as_index=False).agg(observed_min_date=("date", "min"), observed_max_date=("date", "max"), observed_count=("date", "size")))

            full_index = pd.MultiIndex.from_product([frame["country"].dropna().unique(), metric_cols],names=["country", "metric"],)
            metadata = (metadata.set_index(["country", "metric"]).reindex(full_index).reset_index())
            metadata["observed_count"] = metadata["observed_count"].fillna(0).astype("Int64")
            metadata["observed_span_days"] = (metadata["observed_max_date"] - metadata["observed_min_date"]).dt.days.add(1).astype("Int64")
            return metadata

      def _activity_span(frame: pd.DataFrame) -> pd.DataFrame:
            new_cols = [col for col in col_dir["new_act_cols"] if col in frame.columns]
            if not new_cols:
                  raise ValueError("No activity columns are present in the dataframe.")

            positive_activity = frame[new_cols].fillna(0).gt(0).any(axis=1)
            active_rows = frame.loc[positive_activity, ["country", "date"]]
            activity = (active_rows.groupby("country", as_index=False).agg( first_active_date=("date", "min"), last_active_date=("date", "max"), active_observation_dates=("date", "nunique")))
            activity["activity_span"] = (activity["last_active_date"] - activity["first_active_date"]).dt.days + 1
            return activity

      def _expand_entity(group: pd.DataFrame) -> pd.DataFrame:
            full_dates = pd.date_range(group["date"].min(), group["date"].max(), freq="D")
            expanded = group.set_index("date").reindex(full_dates).rename_axis("date").reset_index()

            for col in idx_cols:
                  values = group[col].dropna().unique()
                  if len(values) > 1:
                        entity = group['country'].dropna().iloc[0] if group['country'].notna().any() else '<unknown>'
                        raise ValueError(f"{col!r} is not constant for entity {entity!r}.")
                  expanded[col] = values[0] if len(values) == 1 else pd.NA
            return expanded

      def _fill_cumulative_from_new(group: pd.DataFrame) -> pd.DataFrame:
            """Fill cumulative gaps only where a contiguous daily increment run permits it."""
            group = group.sort_values("date").copy().set_index("date")

            for new_col, cum_col in recoverable_new_cols.items():
                  daily = pd.to_numeric(group[new_col], errors="coerce")
                  cumulative = pd.to_numeric(group[cum_col], errors="coerce")
                  valid_daily = daily.notna()
                  run_id = valid_daily.ne(valid_daily.shift(fill_value=False)).cumsum()

                  reconstructed = pd.Series(False, index=group.index)
                  for _, run_index in group.loc[valid_daily].groupby(run_id[valid_daily]).groups.items():
                        run_index = pd.Index(run_index)
                        run_daily = daily.loc[run_index]
                        prefix = run_daily.cumsum()
                        run_total = cumulative.loc[run_index]
                        anchors = run_total.dropna()

                        if not anchors.empty:
                              anchor_date = anchors.index[0]
                              candidate = anchors.iloc[0] + prefix - prefix.loc[anchor_date]
                        else:
                              first_run_date = run_index[0]
                              previous_date = first_run_date - pd.Timedelta(days=1)
                              if previous_date in cumulative.index and pd.notna(cumulative.loc[previous_date]):
                                    candidate = cumulative.loc[previous_date] + prefix
                              elif first_run_date == group.index.min():
                                    candidate = prefix
                              else:
                                    continue

                        fill_mask = run_total.isna() & candidate.notna()
                        group.loc[run_index[fill_mask], cum_col] = candidate.loc[fill_mask]
                        reconstructed.loc[run_index[fill_mask]] = True

                  audit_key = f"reconstructed:{new_col}->{cum_col}"
                  audit[audit_key] = int(audit.get(audit_key, 0)) + int(reconstructed.sum())
            return group.reset_index()

      def _interpolate_entity(group: pd.DataFrame) -> pd.DataFrame:
            group = group.sort_values("date").copy().set_index("date")
            excluded = set(idx_cols) | set(static_cols) | set(recoverable_new_cols)
            interpolation_cols = [col for col in group.columns if col not in excluded and pd.api.types.is_numeric_dtype(group[col])]

            for col in interpolation_cols:
                  original = pd.to_numeric(group[col], errors="coerce")
                  interpolated = original.interpolate(method="time", limit_area="inside")
                  fill_mask = original.isna() & interpolated.notna()
                  if fill_mask.any():
                        group.loc[fill_mask, col] = interpolated.loc[fill_mask]
                  audit_key = f"interpolated:{col}"
                  audit[audit_key] = int(audit.get(audit_key, 0)) + int(fill_mask.sum())
            return group.reset_index()

      def _finalize_metadata(frame: pd.DataFrame, raw_meta: pd.DataFrame, static_frame: pd.DataFrame, activity: pd.DataFrame) -> pd.DataFrame:
            dynamic_cols = [col for col in frame.columns if col not in {*idx_cols, "date"} and pd.api.types.is_numeric_dtype(frame[col])]
            long = frame[["country", "date", *dynamic_cols]].melt(id_vars=["country", "date"], value_vars=dynamic_cols, var_name="metric", value_name="value")
            available = (long.loc[long["value"].notna()].groupby(["country", "metric"], as_index=False).agg(available_min_date=("date", "min"), available_max_date=("date", "max"), available_count=("date", "size")))
    
            # Add availability for daily metrics that will be recovered with diff(total).
            derived_daily = []
            for country, group in frame.groupby("country", sort=False):
                  group = group.sort_values("date")
                  for new_col, cum_col in recoverable_new_cols.items():
                        cumulative = pd.to_numeric(group[cum_col], errors="coerce")
                        valid = cumulative.notna() & cumulative.shift().notna()
                        if valid.any():
                              dates = group.loc[valid, "date"]
                              derived_daily.append({"country": country, "metric": new_col, "available_min_date": dates.min(), "available_max_date": dates.max(), "available_count": int(valid.sum())})
            if derived_daily:
                  available = pd.concat([available, pd.DataFrame(derived_daily)], ignore_index=True)
    
            metadata = raw_meta.merge(available, on=["country", "metric"], how="left")
            metadata["available_count"] = metadata["available_count"].fillna(0).astype("Int64")
            metadata["is_stored"] = metadata["metric"].isin(frame.columns)
            metadata["recoverable_from"] = metadata["metric"].map(recoverable_new_cols)
            metadata["derivation"] = pd.NA
            metadata.loc[metadata["recoverable_from"].notna(), "derivation"] = "difference"
    
            # Add virtual normalized metrics that were dropped before processor() to save space.
            virtual_rows = []
            for normalized_col, (source_col, factor) in pop_norm.items():
                  source_rows = metadata.loc[metadata["metric"].eq(source_col)].copy()
                  if source_rows.empty:
                        continue
                  source_rows["metric"] = normalized_col
                  source_rows["is_stored"] = False
                  source_rows["recoverable_from"] = source_col
                  source_rows["derivation"] = "population_normalization"
                  source_rows["normalization_source"] = source_col
                  source_rows["normalization_factor"] = float(factor)
                  virtual_rows.append(source_rows)
    
            metadata["normalization_source"] = pd.NA
            metadata["normalization_factor"] = pd.Series(pd.NA, index=metadata.index, dtype="Float64")
            if virtual_rows:
                  metadata = pd.concat([metadata, *virtual_rows], ignore_index=True)
    
            metadata["is_recoverable"] = metadata["recoverable_from"].notna()
            metadata = metadata.merge(activity, on="country", how="left", validate="many_to_one")
            metadata = metadata.merge(static_frame, on="country", how="left", validate="many_to_one")
            return metadata.sort_values(["country", "metric"]).reset_index(drop=True)

      def _selection_maps(metadata: pd.DataFrame) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
            selectable = metadata.loc[metadata["available_count"].fillna(0).gt(0), ["country", "metric"]]
            col_to_country = (selectable.groupby("metric")["country"].agg(lambda values: sorted(set(values))).sort_index().to_dict())
            country_to_col = (selectable.groupby("country")["metric"].agg(lambda values: sorted(set(values))).sort_index().to_dict())
            return col_to_country, country_to_col
  
      df = _data_formatting(df)
      raw_meta = _raw_metric_metadata(df)
  
      activity_df = _activity_span(df)
      valid_entities = activity_df.loc[activity_df["activity_span"] >= MIN_ACTIVITY_DAYS, "country"]
      df = df.loc[df["country"].isin(valid_entities)].copy()
      activity_df = activity_df.loc[activity_df["country"].isin(valid_entities)].copy()
      raw_meta = raw_meta.loc[raw_meta["country"].isin(valid_entities)].copy()
      audit["inactive_entities_removed"] = int(audit["input_entities"] - df["country"].nunique())

      static_df = df.groupby("country", as_index=False)[static_cols].first()
      df = df.drop(columns=static_cols)
  
      rows_before_expansion = len(df)
      df = pd.concat([_expand_entity(group) for _, group in df.groupby("country", sort=False)], ignore_index=True)
      audit["calendar_rows_added"] = int(len(df) - rows_before_expansion)
  
      df = pd.concat([_fill_cumulative_from_new(group) for _, group in df.groupby("country", sort=False)], ignore_index=True)
  
      # Daily increment columns can now be recovered as diff(cumulative) at inference time.
      dropped_new_cols = [col for col in recoverable_new_cols if col in df.columns]
      df = df.drop(columns=dropped_new_cols)
      audit["recoverable_new_columns_dropped"] = dropped_new_cols
  
      df = pd.concat([_interpolate_entity(group) for _, group in df.groupby("country", sort=False)], ignore_index=True)
  
      for col in integer_cols.intersection(df.columns):
            df[col] = pd.to_numeric(df[col], errors="coerce").round().astype("Int64")
  
      meta_df = _finalize_metadata(df, raw_meta, static_df, activity_df)
      col_to_country, country_to_col = _selection_maps(meta_df)
  
      audit["output_rows"] = len(df)
      audit["output_entities"] = int(df["country"].nunique(dropna=True))
      audit["output_columns"] = len(df.columns)

      return ProcessingResult(data=df, audit=audit, metadata=meta_df, col_to_country=col_to_country, country_to_col=country_to_col)

def split_entities(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
      economic_groups = {"High income", "Low income", "Lower middle income", "Upper middle income",
            # Retain compatibility with older OWID labels.
            "High-income countries", "Low-income countries", "Lower-middle-income countries", "Upper-middle-income countries"}
      continents = {"Africa", "Asia", "Europe", "North America", "Oceania", "South America"}
      misc = {"World", "European Union (27)"}
      excluded_countries = {"Turkmenistan", "Transnistria", "Pitcairn"}

      def _take(names: set[str]) -> pd.DataFrame:
            return df.loc[df["country"].isin(names)].drop(columns=["code", "continent"], errors="ignore")

      countries = df.loc[df["continent"].notna()& df["code"].notna()& ~df["country"].isin(excluded_countries)].drop(columns=["code", "continent"], errors="ignore")

      return {"continent": _take(continents), "economic": _take(economic_groups), "misc": _take(misc), "country": countries}

droplist = ["human_development_index", "excess_mortality_cumulative_per_million", "new_vaccinations_smoothed_per_million", "total_deaths_per_million", "new_deaths_per_million", "weekly_icu_admissions_per_million", "icu_patients_per_million", "weekly_hosp_admissions_per_million", "hosp_patients_per_million", "total_tests_per_thousand", "new_tests_per_thousand", "total_vaccinations_per_hundred", "people_vaccinated_per_hundred", "people_fully_vaccinated_per_hundred", "total_boosters_per_hundred", "total_cases_per_million", "new_cases_per_million", "new_cases_smoothed", "new_cases_smoothed_per_million", "new_deaths_smoothed", "new_deaths_smoothed_per_million", "new_tests_smoothed", "new_tests_smoothed_per_thousand", "new_vaccinations_smoothed", "new_people_vaccinated_smoothed", "new_people_vaccinated_smoothed_per_hundred"]

metrics = {
    "full": ["continent", "country", "code", "total_cases", "new_cases", "total_tests","new_tests", "positive_rate", "tests_per_case", "total_vaccinations","people_vaccinated", "people_fully_vaccinated", "total_boosters","new_vaccinations", "hosp_patients", "weekly_hosp_admissions", "icu_patients","weekly_icu_admissions", "total_deaths", "new_deaths", "excess_mortality","excess_mortality_cumulative", "excess_mortality_cumulative_absolute","diabetes_prevalence", "handwashing_facilities", "hospital_beds_per_thousand","stringency_index", "reproduction_rate", "population", "population_density","median_age", "life_expectancy", "gdp_per_capita", "extreme_poverty"],
    "idx_cols": ["continent", "country", "code"],
    "case_cols": ["total_cases", "new_cases"],
    "test_cols": ["total_tests", "new_tests", "positive_rate", "tests_per_case"],
    "vac_cols": ["total_vaccinations", "people_vaccinated", "people_fully_vaccinated","total_boosters", "new_vaccinations"],
    "hosp_cols": ["hosp_patients", "weekly_hosp_admissions", "icu_patients", "weekly_icu_admissions"],
    "mort_cols": ["total_deaths", "new_deaths", "excess_mortality","excess_mortality_cumulative", "excess_mortality_cumulative_absolute"],
    "heal_met": ["diabetes_prevalence", "handwashing_facilities", "hospital_beds_per_thousand"],
    "act_met": ["stringency_index", "reproduction_rate"],
    "perf_met": ["population", "population_density", "median_age", "life_expectancy","gdp_per_capita", "extreme_poverty"],
    "new_act_cols": ["new_cases", "new_tests", "new_vaccinations", "new_deaths"],
    "int_cols": ["total_cases", "new_cases", "total_tests", "new_tests", "total_vaccinations", "people_vaccinated", "people_fully_vaccinated", "total_boosters", "new_vaccinations", "hosp_patients", "weekly_hosp_admissions", "icu_patients", "weekly_icu_admissions", "total_deaths", "new_deaths", "population"],
    "cumulative_cols": ["total_cases", "total_tests", "total_vaccinations", "people_vaccinated", "people_fully_vaccinated", "total_boosters", "total_deaths", "excess_mortality_cumulative", "excess_mortality_cumulative_absolute"],
    "static_cols": ["diabetes_prevalence", "handwashing_facilities", "hospital_beds_per_thousand", "population", "population_density", "median_age", "life_expectancy", "gdp_per_capita", "extreme_poverty"],
}

# Keep only mappings where the left-hand side is a true daily increment of the right-hand side.
new_to_cum_map = {
    "new_cases": "total_cases",
    "new_tests": "total_tests",
    "new_vaccinations": "total_vaccinations",
    "new_deaths": "total_deaths",
}

normalization_map = {
    "total_cases_per_million": ("total_cases", 1_000_000),
    "new_cases_per_million": ("new_cases", 1_000_000),
    "hosp_patients_per_million": ("hosp_patients", 1_000_000),
    "weekly_hosp_admissions_per_million": ("weekly_hosp_admissions", 1_000_000),
    "icu_patients_per_million": ("icu_patients", 1_000_000),
    "weekly_icu_admissions_per_million": ("weekly_icu_admissions", 1_000_000),
    "total_deaths_per_million": ("total_deaths", 1_000_000),
    "new_deaths_per_million": ("new_deaths", 1_000_000),
    "total_tests_per_thousand": ("total_tests", 1_000),
    "new_tests_per_thousand": ("new_tests", 1_000),
    "total_vaccinations_per_hundred": ("total_vaccinations", 100),
    "people_vaccinated_per_hundred": ("people_vaccinated", 100),
    "people_fully_vaccinated_per_hundred": ("people_fully_vaccinated", 100),
    "total_boosters_per_hundred": ("total_boosters", 100),
}

if __name__ == "__main__":

      parser = argparse.ArgumentParser(prog="PreprocessingApp")
      parser.add_argument('-i', '--initialize', default='False')
      args = parser.parse_args()
      if args.initialize:
            format_parent_metadata()

      source = pd.read_csv(INPUT_DATA_FOLDER / "covid_dataset.csv").drop(columns=droplist, errors="ignore")
      result = processor(source, metrics, new_to_cum_map, normalization_map)
  
      for name, subset in split_entities(result.data).items():
            subset.dropna(axis=1, how='all', inplace=True)
            subset.to_csv(PROCESSED_MAIN_DATA_FOLDER / f"covid_{name}.csv", index=False)
  
      result.metadata.to_csv(METADATA_FOLDER / "covid_meta.csv", index=False)
      with open(AUDIT_DATA_FOLDER / "covid_audit.json", "w", encoding="utf-8") as file:
            json.dump(result.audit, file, indent=2, default=str)
      with open(METADATA_FOLDER / "covid_selection_maps.json", "w", encoding="utf-8") as file:
            json.dump({"col_to_country": result.col_to_country,"country_to_col": result.country_to_col,},file,indent=2)

# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
      # def _dataformatting(df: pd.DataFrame) -> pd.DataFrame:
      #       df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d')
      #       df = df.sort_values(["country", "date"]).reset_index(drop=True)
      #       df = df[df['date'].between(DATE_MIN, DATE_MAX)].copy()
      #       audit["out_of_bounds_rows_count"] = int((~df['date'].between(DATE_MIN, DATE_MAX)).sum())
      #       return df

      # def _activity_span(df: pd.DataFrame, col_dir: dict) -> pd.DataFrame:
      #       new_cols = col_dir['new_act_cols']
      #       positive_activity = df[new_cols].fillna(0).gt(0).any(axis=1)
      #       active_rows = df.loc[positive_activity, ['country', 'date']]
      #       activity = active_rows.groupby('country', as_index=False).agg(first_active_date=('date', 'min'), last_active_date = ('date', 'max'), total_unique_dates = ('date', 'nunique'))
      #       activity['activity_span'] = (activity["last_active_date"] - activity["first_active_date"]).dt.days + 1
      #       return activity

      # def _filter_inactive_entities(df: pd.DataFrame, activity: pd.DataFrame) -> pd.DataFrame:      
      #       valid_entities = activity.loc[activity['activity_span'] >= 730, 'country']
      #       return df[df['country'].isin(valid_entities)]

      # def _expand_entity(group: pd.DataFrame) -> pd.DataFrame:
      #       full_dates = pd.date_range(start=group['date'].min(),end=group['date'].max(),freq="D")
      #       expanded = group.set_index('date').reindex(full_dates).rename_axis('date').reset_index()

      #       for col in col_dir['idx_cols']:
      #             values = group[col].dropna().unique()
      #             expanded[col] = values[0] if len(values) == 1 else pd.NA
      #       return expanded

      # df = _dataformatting(df)
      # activity_df = _activity_span(df, col_dir)
      # df = _filter_inactive_entities(df, activity_df)
      # activity_df = activity_df[activity_df['country'].isin(df['country'].unique())]
      # static_df = df.groupby('country')[col_dir['static_cols']].first().reset_index()
      # df.drop(columns=col_dir['static_cols'], inplace=True)
      # meta_df = meta_df.merge(activity_df, on='country', how='right')
      # meta_df = meta_df.merge(static_df, on='country', how='left')
      # del(activity_df, static_df)
      # # meta_df.to_csv(DATA_FOLDER / 'gen_meta.csv', index=False)
      # exp_dfs = [_expand_entity(group) for _, group in df.groupby('country', sort=False)]
      # df = pd.concat(exp_dfs, ignore_index=True)
      # df.to_csv(DATA_FOLDER / 'covid_dataset_exp.csv', index=False)

      
      # def _mask_inactivity(df: pd.DataFrame):
      #       new_cols = col_dir['new_act_cols']
      #       before_activity = df['date'] < df["first_active_date"]
      #       after_activity = df['date'] > df["last_active_date"]

      #       inactivity_mask = before_activity | after_activity

      #       for col in new_cols:
      #             fill_mask = inactivity_mask & df[col].isna()
      #             df.loc[fill_mask, col] = 0
      #       return df

      # def _impute_entity(group: pd.DataFrame, col_dir: dict, new_to_cum: dict, meta: pd.DataFrame) -> pd.DataFrame:
      #       group = group.sort_values('date').copy()
      #       group = group.set_index('date')

      #       first_active = group["first_active_date"].iloc[0]
      #       last_active = group["last_active_date"].iloc[0]

      #       if pd.isna(first_active) or pd.isna(last_active):
      #             return group.reset_index()

      #       activity_mask = ((group.index >= first_active)& (group.index <= last_active))

      #       for col in col_dir['cumulative_cols']:
      #             original = group[col].copy()

      #             interpolated = original.interpolate(method="time",limit_area="inside",)
      #             interpolated = interpolated.ffill()
      #             interpolated = interpolated.fillna(0)

      #             group.loc[activity_mask & original.isna(), col] = (interpolated.loc[activity_mask & original.isna()])

      #             after_active = group.index > last_active
      #             group.loc[after_active & group[col].isna(), col] = (interpolated.loc[after_active & group[col].isna()])

                  

            # for key, val in new_to_cum.items():
            # return group.reset_index()

      # original_rows = len(df)

      # audit["calendar_rows_added"] = len(df) - original_rows

      # activity = _activity_span(df, col_dir)
      # df = df.merge(activity[['country', "first_active_date", "last_active_date"]],on='country',how="left",validate="many_to_one",)

      # return ProcessingResult(data=df,audit=audit, metadata=meta_df)
      # return df


# -------------------------------------------------------------------------------------------

# import json

# def processor(df: pd.DataFrame, col_dir: dict, new_to_cum: dict, pop_norm: dict) -> pd.DataFrame:                #ProcessingResult:

#       audit: dict[str, object] = {"input_rows": len(df),"input_entities": df['country'].nunique(dropna=True)}
#       meta_df = pd.DataFrame()
#       meta_df['country'] = df.country.unique()






















# droplist = ['human_development_index', 'excess_mortality_cumulative_per_million', 'new_vaccinations_smoothed_per_million', 'total_deaths_per_million', 'new_deaths_per_million', 'weekly_icu_admissions_per_million', 'icu_patients_per_million', 'weekly_hosp_admissions_per_million', 'hosp_patients_per_million', 'total_tests_per_thousand', 'new_tests_per_thousand', 'total_vaccinations_per_hundred', 'people_vaccinated_per_hundred', 'people_fully_vaccinated_per_hundred', 'total_boosters_per_hundred', 'total_cases_per_million', 'new_cases_per_million', 'new_cases_smoothed', 'new_cases_smoothed_per_million', 'new_deaths_smoothed', 'new_deaths_smoothed_per_million', 'new_tests_smoothed', 'new_tests_smoothed_per_thousand', 'new_vaccinations_smoothed', 'new_people_vaccinated_smoothed', 'new_people_vaccinated_smoothed_per_hundred']
# df = pd.read_csv(DATA_FOLDER / 'covid_dataset.csv').drop(columns=droplist)

# metrics ={
#     "full": ['continent', 'country', 'code', 'total_cases', 'new_cases', 'total_tests', 'new_tests', 'positive_rate', 'tests_per_case', 'total_vaccinations', 'people_vaccinated', 'people_fully_vaccinated', 'total_boosters', 'new_vaccinations', 'hosp_patients', 'weekly_hosp_admissions', 'icu_patients', 'weekly_icu_admissions', 'total_deaths', 'new_deaths', 'excess_mortality', 'excess_mortality_cumulative', 'excess_mortality_cumulative_absolute', 'diabetes_prevalence', 'handwashing_facilities', 'hospital_beds_per_thousand', 'stringency_index', 'reproduction_rate', 'population', 'population_density', 'median_age', 'life_expectancy', 'gdp_per_capita', 'extreme_poverty'],
#     "idx_cols" : ['continent', 'country', 'code'],

#     "case_cols" : ['total_cases', 'new_cases'],
#     "test_cols" : ['total_tests', 'new_tests', 'positive_rate', 'tests_per_case'],
#     "vac_cols" : ['total_vaccinations', 'people_vaccinated', 'people_fully_vaccinated', 'total_boosters', 'new_vaccinations'],

#     "hosp_cols" : ['hosp_patients', 'weekly_hosp_admissions', 'icu_patients', 'weekly_icu_admissions'],
#     "mort_cols" : ['total_deaths', 'new_deaths', 'excess_mortality', 'excess_mortality_cumulative', 'excess_mortality_cumulative_absolute'],

#     "heal_met" : ['diabetes_prevalence', 'handwashing_facilities', 'hospital_beds_per_thousand'],
#     "act_met" : ['stringency_index', 'reproduction_rate'], 
#     "perf_met" : ['population', 'population_density', 'median_age', 'life_expectancy', 'gdp_per_capita', 'extreme_poverty'],

#     "new_act_cols": ['new_cases', 'new_tests', 'new_vaccinations', 'new_deaths'],
#     "int_cols": ['total_cases', 'new_cases', 'total_tests', 'new_tests', 'total_vaccinations', 'people_vaccinated', 'people_fully_vaccinated', 'total_boosters', 'new_vaccinations', 'hosp_patients', 'icu_patients', 'total_deaths', 'new_deaths', 'excess_mortality', 'excess_mortality_cumulative', 'excess_mortality_cumulative_absolute', 'population'],
#     "cumulative_cols": ['total_cases', 'total_tests', 'total_vaccinations', 'people_vaccinated', 'people_fully_vaccinated', 'total_boosters', 'total_deaths', 'excess_mortality_cumulative', 'excess_mortality_cumulative_absolute'],
#     "static_cols": ['diabetes_prevalence', 'handwashing_facilities', 'hospital_beds_per_thousand', 'population', 'population_density', 'median_age', 'life_expectancy', 'gdp_per_capita', 'extreme_poverty']
#       }

# new_to_cum_map = {'new_cases': 'total_cases',
#                   'new_tests':'total_tests',
#                   'new_vaccinations':'total_vaccinations',
#                   'new_people_vaccinated':'people_vaccinated',
#                   'new_deaths': 'total_deaths',
#                   'excess_mortality': 'excess_mortality_cumulative'}

# normalization_map = {
#     "total_cases_per_million": ("total_cases", 1_000_000),
#     "new_cases_per_million": ("new_cases", 1_000_000),
#     "hosp_patients_per_million": ("hosp_patients", 1_000_000),
#     "weekly_hosp_admissions_per_million": ("weekly_hosp_admissions", 1_000_000),
#     "icu_patients_per_million": ("icu_patients", 1_000_000),
#     "weekly_icu_admissions_per_million": ("weekly_icu_admissions", 1_000_000),
#     "total_deaths_per_million": ("total_deaths", 1_000_000),
#     "new_deaths_per_million": ("new_deaths", 1_000_000),
#     "total_tests_per_thousand": ("total_tests", 1_000),
#     "new_tests_per_thousand": ("new_tests", 1_000),
#     "total_vaccinations_per_hundred": ("total_vaccinations", 100),
#     "people_vaccinated_per_hundred": ("people_vaccinated", 100),
#     "people_fully_vaccinated_per_hundred": ("people_fully_vaccinated", 100),
#     "total_boosters_per_hundred": ("total_boosters", 100)
# }

# df = processor(df, metrics, new_to_cum_map, normalization_map)

# df_eco = df.groupby("country").filter(lambda group: (group["continent"].nunique() != 1 or group["code"].nunique() != 1) and group.name in ['High-income countries', 'Low-income countries', 'Upper-middle-income countries', 'Lower-middle-income countries']).drop(columns=['code', 'continent'])
# df_cont = df.groupby("country").filter(lambda group: (group["continent"].nunique() != 1 or group["code"].nunique() != 1) and group.name in ['Africa', 'Asia', 'North America', 'Oceania', 'South America', 'Europe']).drop(columns=['code', 'continent'])
# df_misc = df.groupby("country").filter(lambda group: (group["continent"].nunique() != 1 or group["code"].nunique() != 1) and group.name in ['European Union (27)', 'World']).drop(columns=['code', 'continent'])
# df_coun = df.groupby("country").filter(lambda group: (group["continent"].nunique() == 1 and group["code"].nunique() == 1) and group.name not in ['Turkmenistan', 'Transnistria', 'Pitcairn']).drop(columns=['code', 'continent'])

# del(df)