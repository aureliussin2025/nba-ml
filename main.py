from fastapi import FastAPI, HTTPException
from nba_api.stats.static import players
from models import Response_ID, Response_ML
from linear_regression import get_MAE

app = FastAPI()

#Get Player ID
@app.get("/nba-ml/player_name", response_model=Response_ID)
def get_player_id(name: str):

    name = name.capitalize().strip()

    player_info = players.find_players_by_full_name(f"^{name}$")

    if player_info == []:
        raise HTTPException(
            status_code=404,
            detail="Player not found, enter valid player name"
        )

    player_id = Response_ID(
        id = player_info[0]["id"]
        )

    return player_id

#Get MAE
@app.get("/nba-ml/player_id", response_model=Response_ML)
def get_player_prediction(id: int):

    player_prediction = get_MAE(id)

    if player_prediction == -1:
        raise HTTPException(
            status_code=422,
            detail="Not enough data in recent seasons"
        )

    mae, plot = player_prediction

    return mae


