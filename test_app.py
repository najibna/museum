# test_app.py
# Comprehensive tests using REAL data — every assignment requirement
#
# =============================================================================
# FILE OVERVIEW
# =============================================================================
# This file contains 40 automated tests that verify every assignment requirement.
# Tests use REAL data (actual Wikipedia download and real CSV files), not fakes.
# Run with: ./run_tests.sh  or  pytest test_app.py -v
#
# HELPER FUNCTIONS (load data once and reuse across tests):
#
#   real_museums()
#     Downloads museums from Wikipedia once and caches them for all tests.
#
#   real_cities()
#     Loads worldcitiespop.csv once and caches it for all tests.
#
#   real_joined()
#     Joins museums with cities once and caches the result for all tests.
#
# FIXTURE:
#
#   full_pipeline  (pytest fixture, session scope)
#     Runs main() once before all full-pipeline tests so the program is not
#     executed 8 separate times.
#
# TESTS BY ASSIGNMENT REQUIREMENT:
#
# --- 1. Retrieve list from Wikipedia (name, city, visits) ---
#   test_wikipedia_url_is_correct          — URL points to Wikipedia museum page
#   test_museums_downloaded_from_wikipedia — at least 10 museums downloaded
#   test_museums_have_required_columns     — columns are museum, city, visits
#   test_museum_names_are_not_empty        — every row has a museum name
#   test_city_names_are_not_empty          — every row has a city name
#   test_visits_are_numbers                — visits are numeric with no gaps
#   test_known_museums_exist_on_wikipedia  — Louvre and British Museum present
#
# --- 2. Filter: museums with > 2,000,000 visitors ---
#   test_min_visits_threshold_is_2_million — MIN_VISITS constant is 2,000,000
#   test_all_museums_above_2_million       — every museum is strictly above limit
#   test_no_museum_at_or_below_2_million   — zero museums at or below limit
#
# --- 3. Store the museum list programmatically ---
#   test_museums_saved_to_csv              — museums.csv file is created
#   test_museums_csv_matches_downloaded_data — saved CSV matches downloaded data
#   test_museums_csv_visits_are_stored_correctly — saved visits respect the filter
#
# --- 4. Join population from world-cities-database ---
#   test_world_cities_file_exists          — worldcitiespop.csv (Kaggle) is present
#   test_cities_loaded_programmatically    — at least 10 cities loaded from CSV
#   test_cities_have_required_columns      — city and population columns exist
#   test_city_populations_are_positive     — all populations are > 0
#   test_join_adds_population_column       — join adds population to museum data
#   test_join_keeps_original_museum_columns — museum, city, visits still present
#   test_join_has_no_missing_population    — every joined row has a population
#   test_join_matches_at_least_one_known_city — Paris museums match with real pop.
#   test_joined_data_has_enough_rows_for_analysis — at least 5 rows for regression
#
# --- 5. Linear regression (population vs visitor influx) ---
#   test_regression_uses_linear_regression_class — uses sklearn LinearRegression
#   test_regression_has_coefficient_and_intercept — model has slope and intercept
#   test_regression_predictions_match_row_count — one prediction per museum row
#   test_regression_r2_score_is_valid      — R² score is between -1 and 1
#   test_regression_predictions_are_numbers — no missing prediction values
#   test_regression_uses_population_to_predict_visits — predictions match formula
#
# --- 6. Plot the regression result ---
#   test_plot_creates_png_file             — make_plot creates a PNG file
#   test_plot_file_is_not_empty            — PNG file has real content (> 1000 bytes)
#   test_plot_file_is_png                  — file starts with valid PNG signature
#
# --- 7. Full pipeline (retrieve, store, join, ML, plot) ---
#   test_full_pipeline_runs_without_error  — main() completes without crashing
#   test_full_pipeline_creates_output_folder — output/ folder exists
#   test_full_pipeline_saves_museums_csv     — museums.csv is saved
#   test_full_pipeline_saves_joined_data     — output/joined_data.csv is saved
#   test_full_pipeline_saves_predictions     — output/final_with_predictions.csv saved
#   test_full_pipeline_saves_regression_plot — output/regression_plot.png is saved
#   test_full_pipeline_row_counts_are_consistent — joined and final have same rows
#   test_full_pipeline_all_museums_still_above_2_million — filter still applied
# =============================================================================

# Import os so tests can check whether files and folders exist on disk.
import os
# Import pytest so we can use fixtures that run setup code once for many tests.
import pytest
# Import pandas so tests can read CSV files and inspect table columns and values.
import pandas as pd
# Import LinearRegression so tests can verify the app uses the correct model class.
from sklearn.linear_model import LinearRegression
# Import functions and constants from app.py so tests can check the real program behavior.
from app import (
    # Import get_museums so tests can verify Wikipedia downloading works.
    get_museums,
    # Import load_cities so tests can verify city CSV loading works.
    load_cities,
    # Import join_population so tests can verify museum and city data are joined correctly.
    join_population,
    # Import train_regression so tests can verify the machine learning step works.
    train_regression,
    # Import make_plot so tests can verify the chart is created correctly.
    make_plot,
    # Import main so tests can run the full end-to-end program.
    main,
    # Import MIN_VISITS so tests can verify the 2 million visitor threshold is correct.
    MIN_VISITS,
    # Import CITIES_FILE so tests can verify the city data filename is correct.
    CITIES_FILE,
    # Import WIKI_URL so tests can verify the Wikipedia page URL is correct.
    WIKI_URL,
)

# _cached_museums starts as None and later stores downloaded museum data to avoid repeat downloads.
_cached_museums = None
# _cached_cities starts as None and later stores loaded city data to avoid repeat file reads.
_cached_cities = None
# _cached_joined starts as None and later stores joined museum-and-population data.
_cached_joined = None


# Define a helper function that returns real museum data, downloading it only once.
def real_museums():
    # Tell Python we want to read and update the module-level variable _cached_museums.
    global _cached_museums
    # If museum data has not been loaded yet, _cached_museums will still be None.
    if _cached_museums is None:
        # Download museums from Wikipedia once and store the result in _cached_museums.
        _cached_museums = get_museums()
    # Return the cached museum table to whichever test called this helper.
    return _cached_museums


# Define a helper function that returns real city data, loading the CSV only once.
def real_cities():
    # Tell Python we want to read and update the module-level variable _cached_cities.
    global _cached_cities
    # If city data has not been loaded yet, _cached_cities will still be None.
    if _cached_cities is None:
        # Load cities from the CSV file once and store the result in _cached_cities.
        _cached_cities = load_cities()
    # Return the cached city table to whichever test called this helper.
    return _cached_cities


# Define a helper function that returns joined museum-and-population data, building it only once.
def real_joined():
    # Tell Python we want to read and update the module-level variable _cached_joined.
    global _cached_joined
    # If joined data has not been created yet, _cached_joined will still be None.
    if _cached_joined is None:
        # Join real museum data with real city data and store the result in _cached_joined.
        _cached_joined = join_population(real_museums(), real_cities())
    # Return the cached joined table to whichever test called this helper.
    return _cached_joined


# ============================================================
# ASSIGNMENT: retrieve list from Wikipedia (name, city, visits)
# ============================================================

# Define a test that checks the Wikipedia URL is correct for the assignment.
def test_wikipedia_url_is_correct():
    # Verify the URL contains "wikipedia.org", proving we use Wikipedia as the source.
    assert "wikipedia.org" in WIKI_URL
    # Verify the URL contains "museum", proving it points to a museum-related page.
    assert "museum" in WIKI_URL.lower()


# Define a test that checks museums are actually downloaded from Wikipedia.
def test_museums_downloaded_from_wikipedia():
    # Load real museum data using the helper and store it in museums.
    museums = real_museums()
    # Verify we got at least 10 museums, meaning the download returned a real non-empty list.
    assert len(museums) >= 10


# Define a test that checks the museum table has the exact columns required by the assignment.
def test_museums_have_required_columns():
    # Load real museum data using the helper and store it in museums.
    museums = real_museums()
    # Verify the columns are exactly museum, city, and visits as required by the assignment.
    assert list(museums.columns) == ["museum", "city", "visits"]


# Define a test that checks every museum row has a non-empty museum name.
def test_museum_names_are_not_empty():
    # Load real museum data using the helper and store it in museums.
    museums = real_museums()
    # Verify every museum name is not blank after removing extra spaces.
    assert museums["museum"].str.strip().ne("").all()


# Define a test that checks every museum row has a non-empty city name.
def test_city_names_are_not_empty():
    # Load real museum data using the helper and store it in museums.
    museums = real_museums()
    # Verify every city name is not blank after removing extra spaces.
    assert museums["city"].str.strip().ne("").all()


# Define a test that checks visitor counts are valid numbers with no missing values.
def test_visits_are_numbers():
    # Load real museum data using the helper and store it in museums.
    museums = real_museums()
    # Verify the visits column contains numeric values, not text.
    assert pd.api.types.is_numeric_dtype(museums["visits"])
    # Verify no visit value is missing in the visits column.
    assert museums["visits"].notna().all()


# Define a test that checks the downloaded list contains famous museums we expect on Wikipedia.
def test_known_museums_exist_on_wikipedia():
    # Load real museum data using the helper and store it in museums.
    museums = real_museums()
    # Convert all museum names to lowercase and store them in names for searching.
    names = museums["museum"].str.lower()
    # Verify at least one museum name contains "louvre".
    assert names.str.contains("louvre").any()
    # Verify at least one museum name contains "british museum".
    assert names.str.contains("british museum").any()


# ============================================================
# ASSIGNMENT: organization = museums with > 2,000,000 visitors
# ============================================================

# Define a test that checks the visitor threshold constant matches the assignment requirement.
def test_min_visits_threshold_is_2_million():
    # Verify MIN_VISITS is exactly 2,000,000 as required by the assignment.
    assert MIN_VISITS == 2000000


# Define a test that checks every museum has strictly more than 2 million visitors.
def test_all_museums_above_2_million():
    # Load real museum data using the helper and store it in museums.
    museums = real_museums()
    # Verify every row has visits greater than MIN_VISITS, not equal to it.
    assert (museums["visits"] > MIN_VISITS).all()


# Define a test that checks no museum is at or below the 2 million visitor limit.
def test_no_museum_at_or_below_2_million():
    # Load real museum data using the helper and store it in museums.
    museums = real_museums()
    # Count rows at or below the limit and verify that count is zero.
    assert (museums["visits"] <= MIN_VISITS).sum() == 0


# ============================================================
# ASSIGNMENT: store programmatically the museum list
# ============================================================

# Define a test that checks the museum list is saved to museums.csv on disk.
def test_museums_saved_to_csv():
    # Call real_museums(), which triggers get_museums() and saves museums.csv.
    real_museums()
    # Verify the museums.csv file exists in the project folder.
    assert os.path.exists("museums.csv")


# Define a test that checks the saved CSV matches the downloaded museum data.
def test_museums_csv_matches_downloaded_data():
    # Load real museum data using the helper and store it in museums.
    museums = real_museums()
    # Read the saved museums.csv file from disk and store it in saved.
    saved = pd.read_csv("museums.csv")
    # Verify the saved file has the same number of rows as the downloaded data.
    assert len(saved) == len(museums)
    # Verify the saved file has the same column names as required by the assignment.
    assert list(saved.columns) == ["museum", "city", "visits"]


# Define a test that checks the saved CSV still respects the visitor threshold filter.
def test_museums_csv_visits_are_stored_correctly():
    # Load real museum data using the helper and store it in museums.
    museums = real_museums()
    # Read the saved museums.csv file from disk and store it in saved.
    saved = pd.read_csv("museums.csv")
    # Verify the smallest saved visit count is still above MIN_VISITS.
    assert saved["visits"].min() > MIN_VISITS


# ============================================================
# ASSIGNMENT: join population from world-cities-database
# ============================================================

# Define a test that checks the city population CSV file exists locally.
def test_world_cities_file_exists():
    # Verify the file named in CITIES_FILE exists so the join step can run.
    assert os.path.exists(CITIES_FILE)


# Define a test that checks city data comes from the full Kaggle world cities database.
def test_cities_loaded_from_kaggle_dataset():
    # Load real city data using the helper and store it in cities.
    cities = real_cities()
    # Verify we loaded thousands of cities from the Kaggle file, not a small hand-made list.
    assert len(cities) >= 10000


# Define a test that checks city data is loaded programmatically from the CSV file.
def test_cities_loaded_programmatically():
    # Load real city data using the helper and store it in cities.
    cities = real_cities()
    # Verify the city file contains at least 10 cities.
    assert len(cities) >= 10


# Define a test that checks the city table has the columns needed for joining.
def test_cities_have_required_columns():
    # Load real city data using the helper and store it in cities.
    cities = real_cities()
    # Verify the city table contains a column named city.
    assert "city" in cities.columns
    # Verify the city table contains a column named population.
    assert "population" in cities.columns


# Define a test that checks all city population values are positive numbers.
def test_city_populations_are_positive():
    # Load real city data using the helper and store it in cities.
    cities = real_cities()
    # Verify every population value is greater than zero.
    assert (cities["population"] > 0).all()


# Define a test that checks joining adds a population column to the museum data.
def test_join_adds_population_column():
    # Load joined real data using the helper and store it in data.
    data = real_joined()
    # Verify the joined table now contains a population column.
    assert "population" in data.columns


# Define a test that checks joining keeps the original museum columns from the assignment.
def test_join_keeps_original_museum_columns():
    # Load joined real data using the helper and store it in data.
    data = real_joined()
    # Verify the museum name column still exists after joining.
    assert "museum" in data.columns
    # Verify the city column still exists after joining.
    assert "city" in data.columns
    # Verify the visits column still exists after joining.
    assert "visits" in data.columns


# Define a test that checks every joined row has a population value.
def test_join_has_no_missing_population():
    # Load joined real data using the helper and store it in data.
    data = real_joined()
    # Verify no row has a missing population after the join step.
    assert data["population"].notna().all()


# Define a test that checks at least one Paris museum matched to a realistic population.
def test_join_matches_at_least_one_known_city():
    # Load joined real data using the helper and store it in data.
    data = real_joined()
    # Filter rows whose city name contains "Paris" and store them in paris.
    paris = data[data["city"].str.contains("Paris", case=False, na=False)]
    # Verify at least one Paris museum row was matched successfully.
    assert len(paris) >= 1
    # Verify the first matched Paris row has a population over 1 million, which looks realistic.
    assert paris.iloc[0]["population"] > 1000000


# Define a test that checks enough museums matched for regression analysis.
def test_joined_data_has_enough_rows_for_analysis():
    # Load joined real data using the helper and store it in data.
    data = real_joined()
    # Verify at least 5 museums have population matches, enough for meaningful regression.
    assert len(data) >= 5


# ============================================================
# ASSIGNMENT: linear regression (population vs visitor influx)
# ============================================================

# Define a test that checks the app uses scikit-learn's LinearRegression class.
def test_regression_uses_linear_regression_class():
    # Train the regression model and store only the model object in model.
    model, _, _ = train_regression(real_joined())
    # Verify model is an instance of LinearRegression, as required by the assignment.
    assert isinstance(model, LinearRegression)


# Define a test that checks the trained model has a coefficient and an intercept.
def test_regression_has_coefficient_and_intercept():
    # Train the regression model and store only the model object in model.
    model, _, _ = train_regression(real_joined())
    # Verify the model has exactly one coefficient because population is the only input feature.
    assert len(model.coef_) == 1
    # Verify the model has an intercept value and it is not missing.
    assert model.intercept_ is not None


# Define a test that checks the model produces one prediction for every museum row.
def test_regression_predictions_match_row_count():
    # Load joined real data using the helper and store it in data.
    data = real_joined()
    # Train the model and store only the predictions list in predictions.
    _, predictions, _ = train_regression(data)
    # Verify the number of predictions equals the number of museum rows in data.
    assert len(predictions) == len(data)


# Define a test that checks the R2 score is within the valid range.
def test_regression_r2_score_is_valid():
    # Train the regression model and store only the score in score.
    _, _, score = train_regression(real_joined())
    # Verify the R2 score is not below -1.
    assert score >= -1
    # Verify the R2 score is not above 1.
    assert score <= 1


# Define a test that checks all predictions are valid numbers with no missing values.
def test_regression_predictions_are_numbers():
    # Train the regression model and store only the predictions list in predictions.
    _, predictions, _ = train_regression(real_joined())
    # Verify every prediction value is present and not NaN.
    assert pd.Series(predictions).notna().all()


# Define a test that checks predictions follow the linear regression formula exactly.
def test_regression_uses_population_to_predict_visits():
    # Load joined real data using the helper and store it in data.
    data = real_joined()
    # Train the model and store the model object and predictions list.
    model, predictions, _ = train_regression(data)
    # Calculate expected predictions by hand using slope times population plus intercept.
    manual = model.coef_[0] * data["population"] + model.intercept_
    # Loop through every row index in the joined data table.
    for i in range(len(data)):
        # Verify each model prediction matches the hand-calculated value within a small tolerance.
        assert abs(predictions[i] - manual.iloc[i]) < 1


# ============================================================
# ASSIGNMENT: plot the result of the regression
# ============================================================

# Define a test that checks make_plot creates a PNG file at the given path.
def test_plot_creates_png_file(tmp_path):
    # Load joined real data, make a copy, and store it in data so we do not modify the cache.
    data = real_joined().copy()
    # Train the model and store only the predictions list in predictions.
    _, predictions, _ = train_regression(data)
    # Add predicted visits to data because make_plot needs that column for the line.
    data["predicted_visits"] = predictions
    # Build a temporary PNG file path inside pytest's temp folder and store it in plot_path.
    plot_path = os.path.join(str(tmp_path), "plot.png")
    # Create the plot file by calling make_plot with the data and temporary path.
    make_plot(data, plot_path)
    # Verify the plot file was actually created on disk.
    assert os.path.exists(plot_path)


# Define a test that checks the created PNG file is not empty.
def test_plot_file_is_not_empty(tmp_path):
    # Load joined real data, make a copy, and store it in data so we do not modify the cache.
    data = real_joined().copy()
    # Train the model and store only the predictions list in predictions.
    _, predictions, _ = train_regression(data)
    # Add predicted visits to data because make_plot needs that column for the line.
    data["predicted_visits"] = predictions
    # Build a temporary PNG file path inside pytest's temp folder and store it in plot_path.
    plot_path = os.path.join(str(tmp_path), "plot.png")
    # Create the plot file by calling make_plot with the data and temporary path.
    make_plot(data, plot_path)
    # Verify the PNG file size is greater than 1000 bytes, meaning it has real image content.
    assert os.path.getsize(plot_path) > 1000


# Define a test that checks the created file is a valid PNG image.
def test_plot_file_is_png(tmp_path):
    # Load joined real data, make a copy, and store it in data so we do not modify the cache.
    data = real_joined().copy()
    # Train the model and store only the predictions list in predictions.
    _, predictions, _ = train_regression(data)
    # Add predicted visits to data because make_plot needs that column for the line.
    data["predicted_visits"] = predictions
    # Build a temporary PNG file path inside pytest's temp folder and store it in plot_path.
    plot_path = os.path.join(str(tmp_path), "plot.png")
    # Create the plot file by calling make_plot with the data and temporary path.
    make_plot(data, plot_path)
    # Open the plot file in binary read mode and store the file object in f.
    with open(plot_path, "rb") as f:
        # Read the first 8 bytes of the file and store them in header.
        header = f.read(8)
    # Verify the first 4 bytes match the standard PNG file signature.
    assert header[:4] == b"\x89PNG"


# ============================================================
# ASSIGNMENT: full pipeline (retrieve, store, join, ML, plot)
# ============================================================

# Create a pytest fixture named full_pipeline that runs once for the whole test session.
@pytest.fixture(scope="session")
# Define the fixture function that runs the complete app before pipeline tests execute.
def full_pipeline():
    """Run main() once for all pipeline tests (not once per test)."""
    # Run the entire program from start to finish exactly as a user would.
    main()


# Define a test that checks the full pipeline runs without raising an error.
def test_full_pipeline_runs_without_error(full_pipeline):
    # Do nothing here because main() already ran successfully in the full_pipeline fixture.
    pass


# Define a test that checks the full pipeline creates the output folder.
def test_full_pipeline_creates_output_folder(full_pipeline):
    # Verify the output directory exists after running the full program.
    assert os.path.isdir("output")


# Define a test that checks the full pipeline saves museums.csv.
def test_full_pipeline_saves_museums_csv(full_pipeline):
    # Verify museums.csv exists after running the full program.
    assert os.path.exists("museums.csv")


# Define a test that checks the full pipeline saves joined data with population values.
def test_full_pipeline_saves_joined_data(full_pipeline):
    # Verify output/joined_data.csv exists after running the full program.
    assert os.path.exists("output/joined_data.csv")
    # Read the joined output CSV file and store it in joined.
    joined = pd.read_csv("output/joined_data.csv")
    # Verify the joined output file contains a population column.
    assert "population" in joined.columns
    # Verify the joined output file has at least 5 rows for analysis.
    assert len(joined) >= 5


# Define a test that checks the full pipeline saves predictions to a final CSV file.
def test_full_pipeline_saves_predictions(full_pipeline):
    # Verify output/final_with_predictions.csv exists after running the full program.
    assert os.path.exists("output/final_with_predictions.csv")
    # Read the final output CSV file and store it in final.
    final = pd.read_csv("output/final_with_predictions.csv")
    # Verify the final output file contains a predicted_visits column.
    assert "predicted_visits" in final.columns
    # Verify no predicted visit value is missing in the final output file.
    assert final["predicted_visits"].notna().all()


# Define a test that checks the full pipeline saves a non-empty regression plot PNG.
def test_full_pipeline_saves_regression_plot(full_pipeline):
    # Verify output/regression_plot.png exists after running the full program.
    assert os.path.exists("output/regression_plot.png")
    # Verify the plot file is larger than 1000 bytes, meaning it contains real image data.
    assert os.path.getsize("output/regression_plot.png") > 1000


# Define a test that checks joined and final output files contain the same number of rows.
def test_full_pipeline_row_counts_are_consistent(full_pipeline):
    # Read the joined output CSV file and store it in joined.
    joined = pd.read_csv("output/joined_data.csv")
    # Read the final output CSV file and store it in final.
    final = pd.read_csv("output/final_with_predictions.csv")
    # Verify both files contain the same number of museum rows.
    assert len(joined) == len(final)


# Define a test that checks the full pipeline still filters museums above 2 million visits.
def test_full_pipeline_all_museums_still_above_2_million(full_pipeline):
    # Read the final output CSV file and store it in final.
    final = pd.read_csv("output/final_with_predictions.csv")
    # Verify every museum in the final output still has visits greater than MIN_VISITS.
    assert (final["visits"] > MIN_VISITS).all()
