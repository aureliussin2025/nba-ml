from nba_api.stats.endpoints import playercareerstats, playergamelog
from nba_api.stats.static import players
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from features import home_or_away_data, time_between_games_data, avg_last_5_data, pts_data, game_dates_data
from models import Response_ML

def get_MAE(player_id: int):
    #mutli year regression:
    s22_23 = playergamelog.PlayerGameLog(
        player_id = player_id,
        season = "2022-23",
        season_type_all_star = "Regular Season",
    )

    s23_24 = playergamelog.PlayerGameLog(
        player_id = player_id,
        season = "2023-24",
        season_type_all_star = "Regular Season",
    )

    s24_25 = playergamelog.PlayerGameLog(
        player_id = player_id,
        season = "2024-25",
        season_type_all_star = "Regular Season",
    )

    s25_26 = playergamelog.PlayerGameLog(
        player_id = player_id,
        season = "2025-26",
        season_type_all_star = "Regular Season",
    )

    s22_df = s22_23.get_data_frames()[0]
    s23_df = s23_24.get_data_frames()[0]
    s24_df = s24_25.get_data_frames()[0]
    s25_df = s25_26.get_data_frames()[0]

    if (len(s22_df) < 6 or len(s23_df) < 6 or len(s24_df) < 6 or len(s25_df) < 6):
        return -1 #return -1 to indicate that not enough data in main

    s22_home_or_away = home_or_away_data(s22_df)
    s23_home_or_away = home_or_away_data(s23_df)
    s24_home_or_away = home_or_away_data(s24_df)
    s25_home_or_away = home_or_away_data(s25_df)

    s22_time_between_games = time_between_games_data(s22_df)
    s23_time_between_games = time_between_games_data(s23_df)
    s24_time_between_games = time_between_games_data(s24_df)
    s25_time_between_games = time_between_games_data(s25_df)

    s22_avg_last_5 = avg_last_5_data(s22_df)
    s23_avg_last_5 = avg_last_5_data(s23_df)
    s24_avg_last_5 = avg_last_5_data(s24_df)
    s25_avg_last_5 = avg_last_5_data(s25_df)

    s22_pts = pts_data(s22_df)
    s23_pts = pts_data(s23_df)
    s24_pts = pts_data(s24_df)
    s25_pts = pts_data(s25_df)

    x_train = pd.DataFrame({
        "avg_last_5": np.concatenate((
            s22_avg_last_5,
            s23_avg_last_5,
            s24_avg_last_5
        )),
        "time_between_games": np.concatenate((
            s22_time_between_games,
            s23_time_between_games,
            s24_time_between_games
        )),
        "home_or_away": np.concatenate((
            s22_home_or_away,
            s23_home_or_away,
            s24_home_or_away
        ))
    })

    y_train = np.concatenate((
        s22_pts,
        s23_pts,
        s24_pts
    ))

    x_test = pd.DataFrame({
        "avg_last_5": s25_avg_last_5,
        "time_between_games": s25_time_between_games,
        "home_or_away": s25_home_or_away
    })

    y_test = s25_pts

    model = LinearRegression()

    model.fit(x_train, y_train)

    pred1 = model.predict(x_test)

    model_mae = mean_absolute_error(y_test, pred1)

    baseline_pred = x_test["avg_last_5"]

    baseline_mae = mean_absolute_error(y_test, baseline_pred)

    mae = Response_ML(
        model_mae = model_mae,
        baseline_mae = baseline_mae
    )

    s25_game_dates = game_dates_data(s25_df)

    results = pd.DataFrame({
        "game_date": s25_game_dates,
        "actual_points": y_test,
        "model_prediction": pred1,
        "rolling_baseline": baseline_pred.to_numpy()
    })

    return mae, results