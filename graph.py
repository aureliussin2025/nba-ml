import matplotlib.pyplot as plt

from linear_regression import get_MAE

PLAYER_ID = input("Enter Player_ID")

evaluation = get_MAE(PLAYER_ID)

if evaluation == -1:
    raise ValueError("Player does not have enough historical data")

metrics, results = evaluation

print(metrics)
print(results.head())
print(results.isna().sum())

ax = results.plot.line(
    x="game_date",
    y=[
        "actual_points",
        "model_prediction",
        "rolling_baseline"
    ],
    figsize=(12, 6)
)

ax.set_title("Anthony Edwards: Actual vs Predicted Points")
ax.set_xlabel("Game Date")
ax.set_ylabel("Points")

plt.tight_layout()

plt.savefig(
    "actual_vs_predicted.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()