# app.py
# Museum visitors vs city population
#
# =============================================================================
# FILE OVERVIEW
# =============================================================================
# This file is the main program. It downloads museum data from Wikipedia,
# joins it with city population data, trains a linear regression model, and
# saves the results plus a chart.
#
# HOW THE PROGRAM RUNS:
#   main() calls everything in order. When you run "python app.py", main()
#   starts at the bottom of this file.
#
# CONSTANTS (settings that never change during a run):
#   WIKI_URL          — Wikipedia page with the most-visited museums list
#   CITIES_FILE       — Kaggle worldcitiespop.csv (city names and populations)
#   CITIES_ZIP        — Kaggle zip archive containing worldcitiespop.csv
#   MIN_VISITS        — keep only museums with more than 2,000,000 visitors
#   OUTPUT_FOLDER     — folder where joined data, predictions, and plot are saved
#   DOWNLOAD_TIMEOUT  — max seconds to wait when downloading from Wikipedia
#   _museums_cache    — stores downloaded museums so we don't fetch twice
#
# FUNCTIONS (what each one does overall):
#
#   clean_number(value)
#     Cleans messy Wikipedia visitor numbers (commas, footnotes) into plain
#     integers so Python can do math with them.
#
#   clean_city_name(city)
#     Cleans city names (e.g. "Washington, D.C." → "Washington") so museum
#     data and city population data can be matched even when names differ slightly.
#
#   column_name_matches(column, words)
#     Returns True if a table column name contains every word in the words list.
#     Used to find the right columns inside Wikipedia tables.
#
#   find_column(columns, words)
#     Searches a list of column names and returns the first one that matches
#     all required words. Returns None if no column is found.
#
#   pick_column(columns, first_word, backup_word)
#     Tries to find a column using first_word; if that fails, tries backup_word.
#     Handles tables that use different names like "Museum" vs "Name".
#
#   parse_museum_table(table)
#     Takes one HTML table from Wikipedia and tries to extract museum, city,
#     and visits columns. Filters to museums above MIN_VISITS. Returns None if
#     the table doesn't have the columns we need.
#
#   read_wikipedia_tables(html)
#     Parses HTML from the Wikipedia page into pandas tables. Tries a fast
#     keyword search first ("Louvre"); falls back to reading all tables.
#
#   get_museums()
#     Downloads the Wikipedia museum page, finds the correct table, cleans the
#     data, saves museums.csv, and returns the museum DataFrame. Caches the
#     result so repeated calls don't re-download.
#
#   load_cities()
#     Reads the Kaggle worldcitiespop.csv file, keeps rows with population data,
#     deduplicates by city name, and returns city and population columns.
#
#   city_match_key(city)
#     Builds a lowercase lookup key from a city name, with aliases for names
#     that differ between Wikipedia and the Kaggle database.
#
#   join_population(museums, cities)
#     Matches each museum to its city's population by cleaning city names in
#     both tables, merging on the cleaned name, and dropping rows with no match.
#
#   train_regression(data)
#     Trains a LinearRegression model using city population to predict museum
#     visits. Returns the trained model, predicted visits, and R² score.
#
#   make_plot(data, output_path)
#     Creates a scatter plot of real data (dots) plus the regression line,
#     labels the axes, and saves the chart as a PNG file.
#
#   main()
#     Runs the full assignment pipeline: download museums → load cities → join
#     data → train regression → save CSVs and plot → print results to the screen.
# =============================================================================

# Import os so we can create folders and work with file paths on the computer.
import os
# Import zipfile so we can extract worldcitiespop.csv from the Kaggle archive zip if needed.
import zipfile
# Import urllib.request so we can download the Wikipedia web page from the internet.
import urllib.request
# Import StringIO so we can treat a text string like a file that pandas can read.
from io import StringIO
# Import pandas and give it the alias pd for reading CSV files and tables.
import pandas as pd
# Import matplotlib, the base library used to create charts and plots.
import matplotlib
# Tell matplotlib to save plots to a file instead of opening a popup window on screen.
matplotlib.use("Agg")
# Import pyplot from matplotlib with the alias plt for making charts.
import matplotlib.pyplot as plt
# Import LinearRegression from scikit-learn so we can train a line-of-best-fit prediction model.
from sklearn.linear_model import LinearRegression
# Import r2_score so we can measure how well our regression model fits the real data.
from sklearn.metrics import r2_score

# WIKI_URL stores the web address of the Wikipedia page with the museum visitor list.
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_most-visited_museums"
# CITIES_FILE stores the Kaggle CSV filename with city names and populations.
CITIES_FILE = "worldcitiespop.csv"
# CITIES_ZIP stores the Kaggle archive zip that contains worldcitiespop.csv.
CITIES_ZIP = "archive (1).zip"
# CITY_ALIASES maps Wikipedia city names to Kaggle city keys when they differ.
CITY_ALIASES = {
    "new york city": "new york",
    "mexico city": "mexico",
    "beijing": "peking",
    "vatican city": "rome",
}
# MIN_VISITS stores the visitor threshold; the assignment requires museums with more than 2 million visits.
MIN_VISITS = 2000000
# OUTPUT_FOLDER stores the name of the folder where we save joined data, predictions, and the plot.
OUTPUT_FOLDER = "output"
# DOWNLOAD_TIMEOUT stores how many seconds to wait before giving up on a slow Wikipedia download.
DOWNLOAD_TIMEOUT = 30
# _museums_cache starts as None and later stores downloaded museum data so we do not download twice.
_museums_cache = None
# _cities_cache starts as None and later stores loaded Kaggle city data so we do not re-read the large CSV.
_cities_cache = None


# Define a function called clean_number that turns messy Wikipedia numbers into integers.
def clean_number(value):
    """
    Turn messy text like '7,726,321[1]' into an integer like 7726321.

    Wikipedia numbers often have commas and footnote marks — this function
    strips those away so Python can do math with the number.
    """
    # Convert value to text using str() and store it in the variable text.
    text = str(value)
    # Remove every comma from text so "7,726,321" becomes "7726321".
    text = text.replace(",", "")
    # Replace every "[" with a space to remove Wikipedia footnote marks like [1].
    text = text.replace("[", " ")
    # Split text at whitespace into a list called parts, for example ["7726321", "1"].
    parts = text.split()
    # Take the first item from parts and store it in first_part, which should be the number.
    first_part = parts[0]
    # Convert first_part to a float then to an int, and store the result in number.
    number = int(float(first_part))
    # Send number back to whoever called this function.
    return number


# Define a function called clean_city_name that standardizes city names for matching between datasets.
def clean_city_name(city):
    """
    Clean up a city name so two sources can be matched.

    Example: "Washington, D.C." becomes "Washington"
    so it can match a city row in our CSV file.
    """
    # Convert city to text, remove leading/trailing spaces, and store the result in name.
    name = str(city).strip()
    # Split name at commas into a list called parts, for example ["Washington", " D.C."].
    parts = name.split(",")
    # Keep only the first part before the comma and store it back in name.
    name = parts[0]
    # Remove any leftover spaces around name so the city name is clean.
    name = name.strip()
    # Send the cleaned city name back to whoever called this function.
    return name


# Define a function that builds a lowercase lookup key for joining museum cities to Kaggle data.
def city_match_key(city):
    """
    Turn a museum city name into a key that matches the Kaggle worldcitiespop.csv file.

    Example: "New York City" becomes "new york" because Kaggle stores it that way.
    """
    # Clean the city name first, for example "Washington, D.C." becomes "Washington".
    name = clean_city_name(city)
    # Convert the cleaned name to lowercase and store it in key.
    key = name.lower()
    # If this key has a known alias in CITY_ALIASES, use the alias instead.
    key = CITY_ALIASES.get(key, key)
    # Return the final lookup key.
    return key


# Define a function that checks whether a column name contains all required words.
def column_name_matches(column, words):
    """Return True if every word appears inside the column name (case-insensitive)."""
    # Convert the column name to lowercase text and store it in name for matching.
    name = str(column).lower()
    # Loop through each word in the words list one at a time.
    for word in words:
        # If this word is missing from the column name, this column is not a match.
        if word not in name:
            # Return False immediately because not all words were found.
            return False
    # If the loop finished without returning False, every word was found, so return True.
    return True


# Define a function that searches column names and returns the first one that matches all words.
def find_column(columns, words):
    """
    Search a list of column names and return the one that contains ALL the words.

    Example: find_column(["Museum", "City", "Visits"], ["visit"])
             might return "Visits" because "visit" is inside "visits".
    """
    # Loop through each column name in the columns list one at a time.
    for column in columns:
        # If this column name contains all words, it is the column we want.
        if column_name_matches(column, words):
            # Return this matching column name and stop searching.
            return column
    # If no column matched, return None to mean "not found".
    return None


# Define a function that tries one keyword first, then a backup keyword, to find a column.
def pick_column(columns, first_word, backup_word):
    """
    Look for a column using first_word; if not found, try backup_word instead.

    Example: pick_column(cols, "museum", "name") tries "museum" first, then "name".
    """
    # Try to find a column whose name contains first_word and store the result in column.
    column = find_column(columns, [first_word])
    # If no column was found, column will be None.
    if column is None:
        # Try again using backup_word in case the table uses a different column name.
        column = find_column(columns, [backup_word])
    # Return whichever column name was found, or None if neither word matched.
    return column


# Define a function that tries to turn one Wikipedia HTML table into a clean museum dataset.
def parse_museum_table(table):
    """
    Try to read one HTML table from Wikipedia and turn it into a clean museum list.

    Returns None if this table doesn't have the columns we need.
    """
    # Get all column names from the table and store them as a regular Python list in columns.
    columns = list(table.columns)
    # Find the museum name column, trying "museum" first and "name" as backup.
    museum_col = pick_column(columns, "museum", "name")
    # Find the city column by searching for the word "city" in column names.
    city_col = find_column(columns, ["city"])
    # Find the visits column, trying "visit" first and "attendance" as backup.
    visit_col = pick_column(columns, "visit", "attendance")
    # Check whether any required column is missing; store True or False in missing_column.
    missing_column = museum_col is None or city_col is None or visit_col is None
    # If a required column is missing, this table is not the museum list we need.
    if missing_column:
        # Return None to tell the caller to skip this table and try another one.
        return None

    # Keep only the three needed columns and store a copy of that smaller table in museums.
    museums = table[[museum_col, city_col, visit_col]].copy()
    # Rename the three columns to the names required by the assignment: museum, city, visits.
    museums.columns = ["museum", "city", "visits"]
    # Convert every museum name to text so all values are stored as strings.
    museums["museum"] = museums["museum"].astype(str)
    # Convert every city name to text so all values are stored as strings.
    museums["city"] = museums["city"].astype(str)
    # Run clean_number on every visits value so visitor counts become integers.
    museums["visits"] = museums["visits"].apply(clean_number)
    # Create a True/False value for each row showing whether visits are above MIN_VISITS.
    big_enough = museums["visits"] > MIN_VISITS
    # Keep only rows where big_enough is True, which satisfies the assignment filter.
    museums = museums[big_enough]
    # Return the cleaned and filtered museum table.
    return museums


# Define a function that reads HTML tables from Wikipedia page content.
def read_wikipedia_tables(html):
    """
    Read tables from Wikipedia HTML.

    We try the fast way first (match one table by keyword). If that fails,
    we fall back to reading every table on the page (slower).
    """
    # Wrap the html string in StringIO so pandas can read it like a file; store it in html_file.
    html_file = StringIO(html)
    # Try the faster method first in case the page contains many tables.
    try:
        # Ask pandas to read only the first table that contains the word "Louvre".
        return pd.read_html(html_file, match="Louvre")
    # If pandas cannot find a matching table, it raises ValueError.
    except ValueError:
        # Move html_file back to the beginning so pandas can read it again from the start.
        html_file.seek(0)
        # Fall back to reading all tables on the page, which is slower but more reliable.
        return pd.read_html(html_file)


# Define a function that downloads museums from Wikipedia and saves them to museums.csv.
def get_museums():
    """
    Download the Wikipedia museum page, find the right table, and save museums.csv.
    """
    # Tell Python we want to read and update the module-level variable _museums_cache.
    global _museums_cache
    # If museums were already downloaded earlier in this program run, reuse them.
    if _museums_cache is not None:
        # Return the cached museum table without downloading again.
        return _museums_cache

    # Print a message so the user knows the program is downloading data from Wikipedia.
    print("Downloading museum list from Wikipedia...", flush=True)
    # Build a web request object and store it in request so we can open the Wikipedia page.
    request = urllib.request.Request(
        # Pass the Wikipedia URL stored in WIKI_URL to the request.
        WIKI_URL,
        # Send a browser-like User-Agent header because Wikipedia may block plain bot requests.
        headers={"User-Agent": "Mozilla/5.0"},
    )
    # Open the web page, wait at most DOWNLOAD_TIMEOUT seconds, and store the connection in page.
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as page:
        # Read the raw downloaded bytes from the page and store them in raw_bytes.
        raw_bytes = page.read()
        # Convert raw_bytes into readable text using UTF-8 encoding and store it in html.
        html = raw_bytes.decode("utf-8")
    # Print a message so the user knows the download finished and parsing is starting.
    print("Parsing Wikipedia table...", flush=True)
    # Parse the HTML into one or more tables and store the list of tables in tables.
    tables = read_wikipedia_tables(html)
    # Try each parsed table one by one until we find the museum list.
    for table in tables:
        # Attempt to convert this table into a museum dataset and store the result in museums.
        museums = parse_museum_table(table)
        # Check whether museums is valid and contains at least one row; store True or False in found_data.
        found_data = museums is not None and len(museums) > 0
        # If this table gave us usable museum data, save it and return it.
        if found_data:
            # Save the museum table to museums.csv as required by the assignment.
            museums.to_csv("museums.csv", index=False)
            # Remember this museum table in _museums_cache for later calls in the same run.
            _museums_cache = museums
            # Print how many museums were found so the user sees progress.
            print("Found", len(museums), "museums.", flush=True)
            # Return the museum table to the caller.
            return museums
    # If no table on the page worked, stop the program with a clear error message.
    raise Exception("Could not find museum table on Wikipedia.")


# Define a function that makes sure the Kaggle cities CSV exists, extracting it from the zip if needed.
def ensure_cities_file():
    """Extract worldcitiespop.csv from the Kaggle zip when the CSV is not already present."""
    # If worldcitiespop.csv already exists on disk, nothing needs to be done.
    if os.path.exists(CITIES_FILE):
        return
    # If the Kaggle zip archive exists, extract worldcitiespop.csv from it.
    if os.path.exists(CITIES_ZIP):
        with zipfile.ZipFile(CITIES_ZIP, "r") as archive:
            archive.extract(CITIES_FILE)
        return
    # Stop with a clear error if neither the CSV nor the zip file is available.
    raise FileNotFoundError(
        f"Missing {CITIES_FILE}. Download the Kaggle world-cities-database zip "
        f"and save it as '{CITIES_ZIP}' in the project folder."
    )


# Define a function that loads city population data from the Kaggle CSV file.
def load_cities():
    """Read the Kaggle worldcitiespop.csv file and return city names with populations."""
    # Tell Python we want to read and update the module-level variable _cities_cache.
    global _cities_cache
    # If city data was already loaded earlier in this program run, reuse it.
    if _cities_cache is not None:
        return _cities_cache
    # Make sure worldcitiespop.csv exists, extracting from the zip if necessary.
    ensure_cities_file()
    # Read the Kaggle CSV file; latin-1 encoding handles accented city names in the file.
    raw = pd.read_csv(CITIES_FILE, encoding="latin-1", low_memory=False)
    # Rename Kaggle columns to the names we use in this project.
    raw = raw.rename(columns={
        "Country": "country",
        "City": "city_key",
        "AccentCity": "city",
        "Region": "region",
        "Population": "population",
    })
    # Fill missing AccentCity values with city_key so every row has a city name.
    raw["city"] = raw["city"].fillna(raw["city_key"]).astype(str)
    # Normalize city_key to lowercase text for matching against museum city names.
    raw["city_key"] = raw["city_key"].astype(str).str.lower().str.strip()
    # Convert population values to numbers; invalid values become NaN.
    raw["population"] = pd.to_numeric(raw["population"], errors="coerce")
    # Drop rows that have no population value.
    raw = raw.dropna(subset=["population"])
    # Drop rows where population is zero or negative.
    raw = raw[raw["population"] > 0]
    # Build city_for_match from city_key, applying aliases where Wikipedia names differ.
    raw["city_for_match"] = raw["city_key"].map(lambda key: CITY_ALIASES.get(key, key))
    # For duplicate city names, keep the row with the largest population.
    best_row_index = raw.groupby("city_for_match")["population"].idxmax()
    cities = raw.loc[best_row_index].copy()
    # Convert population to integers for the final output table.
    cities["population"] = cities["population"].astype(int)
    # Remember this city table in _cities_cache for later calls in the same run.
    _cities_cache = cities[["city", "city_for_match", "population"]]
    # Return only the columns needed for joining with museum data.
    return _cities_cache


# Define a function that joins museum rows with matching city population rows.
def join_population(museums, cities):
    """
    Match each museum row to its city's population.

    We clean city names in BOTH tables first so "Washington, D.C." and "Washington"
    can match the same row.
    """
    # Make a copy of museums so we do not change the original table passed into this function.
    museums = museums.copy()
    # Add a helper column city_for_match using city_match_key on each museum city name.
    museums["city_for_match"] = museums["city"].apply(city_match_key)
    # Make a copy of cities so we do not change the original city table.
    cities = cities.copy()
    # city_for_match was already built in load_cities(); keep only columns needed for the join.
    city_info = cities[["city_for_match", "population"]]
    # Merge museum rows with city population rows where city_for_match is the same.
    joined = museums.merge(city_info, on="city_for_match", how="left")
    # Remove the temporary helper column because we no longer need it after joining.
    joined = joined.drop(columns=["city_for_match"])
    # Drop museum rows that did not get a population match, since regression needs population.
    joined = joined.dropna(subset=["population"])
    # Return the combined museum-and-population table.
    return joined


# Define a function that trains a linear regression model on population and visits.
def train_regression(data):
    """
    Train a linear regression model: find the best straight line that predicts
    museum visits from city population.

    Returns:
    - model: the trained line (slope and intercept)
    - predictions: what the model guesses for each museum
    - score: R² (0 = useless, 1 = perfect fit)
    """
    # Store the population column as a one-column table in population for model input X.
    population = data[["population"]]
    # Store the visits column in visits because that is the value we want the model to predict.
    visits = data["visits"]
    # Create a new empty LinearRegression model object and store it in model.
    model = LinearRegression()
    # Train the model by learning the best line that maps population to visits.
    model.fit(population, visits)
    # Use the trained model to predict visits for each population value and store in predictions.
    predictions = model.predict(population)
    # Calculate how well predictions match real visits and store the R2 score in score.
    score = r2_score(visits, predictions)
    # Return the trained model, its predictions, and the R2 score to the caller.
    return model, predictions, score


# Define a function that draws a scatter plot and regression line, then saves it as PNG.
def make_plot(data, output_path):
    """Create a scatter plot of real data plus the regression line, and save it as PNG."""
    # Create a new empty matplotlib figure to draw the chart on.
    plt.figure()
    # Plot each museum as a dot using population on x-axis and visits on y-axis.
    plt.scatter(data["population"], data["visits"], label="Real data")
    # Sort the data by population so the regression line is drawn from left to right neatly.
    sorted_data = data.sort_values("population")
    # Draw the regression line using sorted population and predicted visits values.
    plt.plot(
        # Use sorted population values as the x-coordinates of the line.
        sorted_data["population"],
        # Use sorted predicted visits values as the y-coordinates of the line.
        sorted_data["predicted_visits"],
        # Label this line "Linear regression" in the chart legend.
        label="Linear regression",
    )
    # Set the chart title shown at the top of the plot.
    plt.title("Museum Visits vs City Population")
    # Label the horizontal axis so viewers know it represents city population.
    plt.xlabel("City Population")
    # Label the vertical axis so viewers know it represents museum visits.
    plt.ylabel("Museum Visits")
    # Show the legend that explains the dots and the line.
    plt.legend()
    # Save the chart image to the file path given in output_path.
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    # Close the figure to free memory after saving the plot.
    plt.close()


# Define the main function that runs the full assignment workflow from start to finish.
def main():
    """
    main() runs the whole program step by step.
    This is the function that ties everything together.
    """
    # Create the output folder if it does not already exist.
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    # Step 1: download museums from Wikipedia and store the result in museums.
    museums = get_museums()
    # Step 2: load city populations from the CSV file and store the result in cities.
    cities = load_cities()
    # Step 3: join museums with city populations and store the combined table in data.
    data = join_population(museums, cities)
    # Save the joined museum-and-population data to a CSV file in the output folder.
    data.to_csv(OUTPUT_FOLDER + "/joined_data.csv", index=False)
    # Step 4: train the regression model and store the model, predictions, and score.
    model, predictions, score = train_regression(data)
    # Add a new column to data containing the model's predicted visit counts.
    data["predicted_visits"] = predictions
    # Save the final table with predictions to a CSV file in the output folder.
    data.to_csv(OUTPUT_FOLDER + "/final_with_predictions.csv", index=False)
    # Step 5: create and save the regression plot as a PNG file in the output folder.
    make_plot(data, OUTPUT_FOLDER + "/regression_plot.png")
    # Print how many museum rows were used in the analysis.
    print("Rows used:", len(data))
    # Print a heading before showing the regression equation.
    print("Regression equation:")
    # Store the rounded slope of the regression line in slope.
    slope = round(model.coef_[0], 4)
    # Store the rounded intercept of the regression line in intercept.
    intercept = round(model.intercept_, 2)
    # Print the regression equation in the form visits = slope * population + intercept.
    print("visits =", slope, "* population +", intercept)
    # Print the R2 score rounded to 4 decimal places.
    print("R2 score:", round(score, 4))
    # Tell the user where the output files were saved.
    print("Files saved in", OUTPUT_FOLDER + "/ folder.")


# This condition is True only when someone runs "python app.py" directly.
if __name__ == "__main__":
    # Start the full program by calling main().
    main()
