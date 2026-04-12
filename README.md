# House Prices - Advanced Regression Techniques

## კონკურსის და პროექტის მიმოხილვა

კონკურსის მიზანია სახლის ფასის პროგნოზირება, მისი მახასიათებლების მიხედვით. მონაცემებზე დავატრეინებ სხვადასხვა მოდელებს და ამოვარჩევ საუკეთესოს.

---

## რეპოზიტორიის სტრუქტურა

```
House_Prices/
│
├── model-experiment.ipynb     ← EDA, preprocessing, ექსპერიმენტები
├── model-inference.ipynb      ← საუკეთესო მოდელის ჩამოტვირთვა, პროგნოზი, submission
└── README.md
```

| ფაილი | აღწერა |
|---|---|
| `model-experiment.ipynb` | მთავარი notebook EDA-სთვის და მოდელების ექსპერიმენტებისთვის |
| `model-inference.ipynb` | MLflow-იდან მოდელის ჩატვირთვა, Kaggle-ის ტესტ სეტის ტრანსფორმაცია და submission გენერაცია |

---

## თანმიმდევრობა

```
Drop high-NaN columns
    ↓
Drop low-variance columns
    ↓
Impute missing values
    ↓
Feature engineering
    ↓
Encode categorical variables
    ↓
Feature selection
    ↓
Train model
```

---

## მონაცემთა გაწმენდა და დამუშავება

### 1. გამოტოვებული მნიშვნელობების მქონე სვეტების წაშლა

სვეტები, სადაც missing value-ების პროცენტულობა 92%-ზე მაღალი იყო, ამოვშალე. ასეთი სვეტების ცარიელი მნიშვნელობების შევსება უფრო მეტ ხმაურს გამოიწვევდა ვიდრე რაიმე დამატებით ინფორმაციას, ამიტომ წავშალე სვეტები: `PoolQC`, `MiscFeature`, `Alley`.

<img width="600" alt="missing values" src="https://github.com/user-attachments/assets/f96e06f8-05a1-4ecb-9956-b6c9e816073e" />

### 2. Id სვეტის წაშლა

წავშალე `Id` სვეტი, რადგან ყველა მნიშვნელობა უნიკალური იქნებოდა და არ ატარებს სწავლების პროცესში არანაირ ღირებულებას.

<img width="500" alt="distribution" src="https://github.com/user-attachments/assets/70bc906c-3d9e-4df9-b5d3-5f52e3fe21bd" />

### 3. მაღალი დომინანტურობის სვეტების წაშლა

Threshold-ად ავიღე 95% — სვეტები, რომლებსაც 95%-ზე მეტი მონაცემისთვის ერთი მნიშვნელობა ჰქონდათ წავშალე, რადგან თითქმის კონსტანტებია და არ აქვს ღირებულება.

წაშლილი სვეტები: `Utilities`, `Street`, `PoolArea`, `Condition2`, `RoofMatl`, `3SsnPorch`, `LowQualFinSF`, `Heating`, `MiscVal`

<img width="700" alt="dominance" src="https://github.com/user-attachments/assets/a4949dd5-958f-4f45-8e7e-5429e4b53a1e" />

---

## NA მნიშვნელობების შევსება (Imputation)

| სვეტის ტიპი | სტრატეგია | მიზეზი |
|---|---|---|
| რიცხვითი | მედიანა | მდგრადია outliers-ების მიმართ |
| კატეგორიული | მოდა (Mode) | ყველაზე ხშირი მნიშვნელობა ლოგიკური შემცვლელია |

---

## Feature Engineering

შევქმენი ახალი ცვლადები. ძირითადი სამიზნე მოდელი ამ შემთხვევაში არის Linear Regression, რადგან უფრო საჭიროა აქ დამატებით პატერნების მიცემა. ხეებისთვის უფრო მარტივია დამოკიდებულებების დაჭერა, ბუსტინგ მეთოდებიც საკმარისად ჭკვიანია და შეუძლია თავად აღმოჩენა.

### შექმნილი ახალი სვეტები

**ჯამური ფართობი და რაოდენობები:**

`TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF` — მსგავსი განაწილება აქვთ და ერთად უფრო მნიშვნელოვან ინფორმაციას გვაძლევენ.

<img width="500" alt="TotalSF distribution" src="https://github.com/user-attachments/assets/1bd1b11a-5727-4564-a982-aea4eb022ede" />
<img width="300" alt="TotalSF scatter" src="https://github.com/user-attachments/assets/013386e4-64eb-4100-bf6a-6eb3313a6164" />

`TotalBathrooms = FullBath + 0.5 * HalfBath + BsmtFullBath + 0.5 * BsmtHalfBath`

<img width="300" alt="TotalBathrooms" src="https://github.com/user-attachments/assets/f0026e2d-d679-4c84-b8c1-59749b2e2eb1" />

**შეფასება:**

`OverallScore = OverallQual * OverallCond` — უპირატესობა ენიჭება მაღალი ხარისხისა და კარგი მდგომარეობის სახლს. შეფასების განმსაზღვრელი ორივე მახასიათებელი ლოგიკურად ცვლის საერთო შეფასებას.

**კატეგორიულად გადაქცევა:**

რამდენიმე რიცხვითი ცვლადი გადავაქციე კატეგორიულად, რადგან რეალურად მხოლოდ მათი არსებობა/არარსებობა იყო მნიშვნელოვანი: `HasFireplace`, `HasGarage`, `HasBasement`

**ასაკი:**

`HouseAge = YrSold - YearBuilt` — ფასს აშენების წელზე მეტად განსაზღვრავს მისი ასაკი (სხვაობა გაყიდვისა და აშენების წლებს შორის).

---

## One-Hot Encoding

კატეგორიული ცვლადები გადავაქციე რიცხვითად 0/1 ფორმატში.

---

## Feature Selection

**1. Target-თან კორელაციის ფილტრი**

Target-თან 0.05-ზე ნაკლები კორელაციის მქონე სვეტები წავშალე. ასეთი ცვლადები არ არიან ინფორმაციის მომტანი მოდელისთვის, მხოლოდ შეიძლება დააბნიონ.

**2. მულტიკოლინეარობის გაფილტვა**

თუ ორ ცვლადს ერთმანეთთან კორელაცია 0.95-ზე მეტი აქვს, ვტოვებ ერთს. ასეთი ცვლადები მხოლოდ ხმაურს იწვევენ, შესაბამისად, მათი წაშლა უკეთეს შედეგს იძლევა (Linear Regression-ის მაგალითი დაბლა).

---

## Scaling

იმისათვის, რომ ყველა სვეტს თანაბარი წვლილი შეეტანა სწავლების პროცესში, გამოვიყენე სტანდარტიზაცია. გარდაქმნის მონაცემებს ისე, რომ თითოეულ სვეტს აქვს საშუალო 0 და სტანდარტული გადახრა 1.

---

## მოდელები და შედეგები

### Linear Regression

| Experiment | Train R² | Test R² | Train RMSE | Test RMSE | Overfit Gap |
|:---|:---:|:---:|:---:|:---:|:---:|
| Baseline (no feature engineering) | 0.9212 | 0.9054 | 0.1096 | 0.1329 | 0.0158 |
| Final feature engineering | 0.9385 | 0.9095 | 0.0968 | 0.1300 | 0.0290 |
| Feature selection + multicollinearity handling | 0.9270 | 0.9139 | 0.1055 | 0.1267 | 0.0130 |
| With scaling | 0.9270 | 0.9140 | 0.1055 | 0.1266 | 0.0130 |

- Feature engineering აუმჯობესებს საერთო მუშაობას ბეისლაინთან შედარებით, ამცირებს RMSE-ს და ზრდის R² მეტრიკას. Overfitting იზრდება დამატებითი სვეტების შემოღებით.
- Feature selection და multicollinearity handling იძლევა ყველაზე კარგ ბალანსს bias-სა და variance-ს შორის.
- Scaling მინიმალურად აუმჯობესებს საერთო შედეგს.
- საერთო ჯამში Test RMSE უმჯობესდება 0.1329-დან 0.1266-მდე.

---

### Decision Tree

| Model | max_depth | Train R² | Test R² | Train RMSE | Test RMSE | Overfit Gap |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Decision Tree | None | 1.0000 | 0.7982 | 0.0000 | 0.1941 | 0.1941 |
| Decision Tree | 5 | 0.8378 | 0.7841 | 0.1572 | 0.2007 | 0.0435 |
| Decision Tree | 8 | 0.9573 | 0.8190 | 0.0807 | 0.1838 | 0.1031 |

ხეები overfit-ისკენ არიან მიდრეკილები, რასაც მაქსიმალური სიღრმის შეზღუდვის გარეშე დატრეინებულ მოდელში ცხადად ვხედავთ — Train RMSE არის ნულის ტოლი, როცა ტესტზე თითქმის 0.2 ხდება. 0-ზე ძალიან დიდი overfit-ია, 5-ზე დიდი აცდენაა, 8 ყველაზე ნორმალურია.

**Feature Engineering-ის გავლენა (Depth 8):**

| Experiment | Train R² | Test R² | Train RMSE | Test RMSE | Overfit Gap |
|:---|:---:|:---:|:---:|:---:|:---:|
| DT (Depth 8 - No Engineering) | 0.9573 | **0.8190** | 0.0807 | **0.1838** | 0.1031 |
| DT (Depth 8 - With Engineering) | 0.9573 | 0.8190 | 0.0810 | 0.1925 | 0.1115 |

Feature-ებმა გააუარესა შედეგი — Decision Tree წრფივ დამოკიდებულებებს თავადაც სწავლობს და დამატებით სვეტებს მისთვის ხმაური მოაქვს.

---

### Random Forest

| Experiment | Train R² | Test R² | Train RMSE | Test RMSE | Overfit Gap |
|:---|:---:|:---:|:---:|:---:|:---:|
| RF (Without Engineering) | 0.9814 | 0.8848 | 0.0533 | 0.1466 | 0.0933 |
| RF (With Engineering) | 0.9829 | **0.8873** | 0.0510 | **0.1450** | 0.0940 |
| RF (With Engineering / max_depth=20) | 0.9827 | 0.8883 | 0.0512 | 0.1443 | 0.0931 |

სიღრმის შეცვლით overfit მინიმალურად მცირდებოდა, რაც არ არის საკმარისი, RF-მა მინიმალურ RMSE-ს მიაღწია 0.144.

---

### XGBoost — საუკეთესო მოდელი

| Experiment | Train R² | Test R² | Train RMSE | Test RMSE | Overfit Gap |
|:---|:---:|:---:|:---:|:---:|:---:|
| XGBoost (best model) | 0.9577 | **0.9160** | 0.0803 | **0.1252** | 0.0449 |
| XGBoost (+ feature engineering) | 0.9577 | 0.9157 | 0.0803 | 0.1254 | 0.0451 |

**საუკეთესო ჰიპერპარამეტრები:** `n_estimators=2500`, `max_depth=2`, `learning_rate=0.01`

დაბალი learning rate (0.01) + ბევრი ხე (2500) + მცირე სიღრმე (2) — თითოეული ხე სათითაოდ ცოტას სწავლობს, მაგრამ ბევრი ხე განაზოგადებს შედეგებს და საუკეთესო, ყველაზე ნაკლები ერორი სწორედ ამ მოდელს აქვს ვალიდაციაზე.

**Feature engineering-მა შედეგები გააუარესა** — XGBoost ძლიერი მოდელია და თავად შეუძლია nonlinearities აღმოჩენა მონაცემებში. ხელოვნურად დამატებულმა სვეტებმა სავარაუდოდ ვარიაცია გაზარდა და ამიტომ გაუარესდა შესრულება.

---

## მოდელების საბოლოო შედარება

| მოდელი | Test RMSE |
|:---|:---:|
| Decision Tree (depth=8) | 0.1838 |
| Random Forest (depth=20) | 0.1443 |
| Linear Regression (with selection) | 0.1266 |
| **XGBoost (best)** | **0.1252** |

---

## MLflow Tracking

ექსპერიმენტების სანახავად: [DagsHub MLflow](https://dagshub.com/gvakh23/ML_assignment1.mlflow)

**დალოგილი მეტრიკები:** `train_rmse`, `test_rmse`, `train_r2`, `test_r2`, `overfit_gap`

**დალოგილი პარამეტრები:** `model`, `n_estimators`, `max_depth`, `learning_rate`, `engineered_features`, `imputation_strategy`, `encoding`, `correlation_threshold`

**Tags:** `change` — რა შეიცვალა წინა run-თან შედარებით, `reason` — რატომ განხორციელდა ცვლილება


**Kaggle Score: 0.13**

