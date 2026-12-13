# Машинне навчання — лабораторні роботи

| № | Тема | Набір даних | Код |
|---|------|-------------|-----|
| 1 | Методи розв'язання задачі класифікації (LR, Naive Bayes, SVM, Random Forest, Decision Tree, k-NN) | Breast Cancer Wisconsin (scikit-learn) | [lab1/lab1.py](lab1/lab1.py) |
| 2 | Методи розв'язання задачі кластеризації (K-Means, GMM, DBSCAN, Mean Shift, агломеративна та ін.) | Wine (scikit-learn) | [lab2/lab2.py](lab2/lab2.py) |
| 3 | Асоціативні правила та рекомендаційна система (Apriori, Eclat, FP-Growth) | Groceries | [lab3/lab3.py](lab3/lab3.py) |

## Запуск

```bash
pip install -r requirements.txt
python lab1/lab1.py
python lab2/lab2.py
python lab3/lab3.py
```

Кожен скрипт зберігає графіки в папку `figs/` і числові результати в `results.json` поруч із собою.
Потрібен Python 3.10 або новіший.
