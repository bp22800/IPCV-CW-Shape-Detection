import matplotlib.pyplot as plt

#      Stage 0   Stage 1    Stage 2
tpr = [1,        1,         1]
fpr = [1,        0.0164799, 0.000523583]

plt.title('TPR against FPR')
plt.plot(fpr[0], tpr[0], 'bx', label='Stage 0')
plt.plot(fpr[1], tpr[1], 'rx', label='Stage 1')
plt.plot(fpr[2], tpr[2], 'gx', label='Stage 2')
plt.plot([0, 1], [0, 1],'k--', label='Random classifier') # plot dotted black line for y = x
plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate (TPR)')
plt.legend()
plt.show()
