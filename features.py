import pandas as pd
import numpy as np

def home_or_away_data(season_df):

    home_or_away = np.empty([len(season_df)])
    for i in range(len(season_df)):
        if "@" in season_df.MATCHUP.iloc[::-1].iloc[i]:
            home_or_away[i] = 0
        else:
            home_or_away[i] = 1

    home_or_away_test = np.empty([len(season_df) - 5])
    for i in range(5, len(season_df)):
        home_or_away_test[i-5] = home_or_away[i]

    return home_or_away_test

def time_between_games_data(season_df):

    season_df.GAME_DATE = pd.to_datetime(season_df.GAME_DATE)

    time_between_games = np.empty([len(season_df) - 1])

    for i in range (1, len(season_df)):
        difference = season_df.GAME_DATE.iloc[::-1].iloc[i] - season_df.GAME_DATE.iloc[::-1].iloc[i-1]
        time_between_games[i-1] = difference.days

    time_between_games_test = np.empty([len(season_df) - 5])
    for i in range(5, len(season_df)):
        time_between_games_test[i-5] = time_between_games[i-1]

    return time_between_games_test

def avg_last_5_data(season_df):

    avg_last_5 = np.empty([len(season_df) - 5])

    for i in range(5, len(season_df)):
        avg_last_5[i-5] = season_df.PTS.iloc[::-1].iloc[i-5:i].mean()
        
    return avg_last_5

def pts_data(season_df):

    pts = np.empty([len(season_df) - 5])

    for j in range(5, len(season_df)):
        pts[j-5] = season_df.PTS.iloc[::-1].iloc[j]

    return pts

def game_dates_data(season_df):

    game_dates_df = pd.to_datetime(season_df.GAME_DATE)

    game_dates_df = game_dates_df.iloc[::-1].iloc[5:]

    return game_dates_df.to_numpy()
