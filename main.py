from nba_api.stats.endpoints import playercareerstats, playergamelog
from nba_api.stats.static import players
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 'id'1630162, AthonyEdwards
AE_log = playergamelog.PlayerGameLog(
    player_id = 1630162,
    season = "2024-25",
    season_type_all_star = "Regular Season",
)

AE_df = AE_log.get_data_frames()[0]

"""
AE_df.GAME_DATE -> dates (b2b)
AE_df.PTS -> points (last 5, last 10)
AE_df.MATCHUP -> home/away
"""

#conisder home/away matchups

home_or_away = np.empty([len(AE_df)])

for i in range(len(AE_df)):
    if "@" in AE_df.MATCHUP.iloc[::-1].iloc[i]:
        home_or_away[i] = 0
    else:
        home_or_away[i] = 1

home_or_away_test = np.empty([len(AE_df) - 5])
for i in range(5, len(AE_df)):
    home_or_away_test[i-5] = home_or_away[i]
#consider time between games

AE_df.GAME_DATE = pd.to_datetime(AE_df.GAME_DATE)

time_between_games = np.empty([len(AE_df) - 1])

for i in range (1, len(AE_df)):
    difference = AE_df.GAME_DATE.iloc[::-1].iloc[i] - AE_df.GAME_DATE.iloc[::-1].iloc[i-1]
    time_between_games[i-1] = difference.days

time_between_games_test = np.empty([len(AE_df) - 5])
for i in range(5, len(AE_df)):
    time_between_games_test[i-5] = time_between_games[i-1]

#find rolling avg of last 5
#create a numpy array for the ppg for last 5 games
avg_last_5 = np.empty([len(AE_df) - 5])

for i in range(5, len(AE_df)):
    avg_last_5[i-5] = AE_df.PTS.iloc[::-1].iloc[i-5:i].mean()

#y-axis pts
pts = np.empty([len(AE_df) - 5])

for j in range(5, len(AE_df)):
    pts[j-5] = AE_df.PTS.iloc[::-1].iloc[j]


x = pd.DataFrame({
    "last_5_ppg": avg_last_5,
    "time_between_games": time_between_games_test,
    "home_or_away": home_or_away_test
})

x_train, x_test, y_train, y_test = train_test_split(
    x,
    pts,
    test_size = 0.2,
    shuffle=False,
)

model = LinearRegression()

model.fit(x_train, y_train)

pred = model.predict(x_test)

print(mean_absolute_error(y_test, pred))