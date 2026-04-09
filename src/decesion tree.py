import joblib
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

dt_model = joblib.load("models/decision_tree.joblib")
feature_names = [
    "khối lượng (tấn)",
    "điểm đổ rác",
    "giờ thu gom",
    "ngày trong tuần thu gom",
    "buổi trong ngày thu gom"]
class_names = [
    "rác thải khác",
    "rác tái chế",
    "rác hữu cơ",
    "rác cồng kềnh"]

plt.figure(figsize=(20, 10))  
plot_tree(
    dt_model,
    feature_names=feature_names,
    class_names=class_names,
    filled=True,
    rounded=True,
    impurity=True,
    fontsize=5,            
    max_depth=3                 )
plt.title(
    "Cây quyết định phân loại rác",
    fontsize=18)
plt.tight_layout(pad=2.5)     
plt.show()
