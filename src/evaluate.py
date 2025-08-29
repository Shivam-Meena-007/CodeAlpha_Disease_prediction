from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

def print_report(y_true, y_pred):
    print(classification_report(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred)
    try:
        sns.heatmap(cm, annot=True, fmt='d')
        plt.title('Confusion matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()
    except Exception:
        pass
