
import os
import pandas as pd
import statsmodels.api as sm

from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import jarque_bera


def statistical_analysis(X_train, y_train):

    # Membuat folder output jika belum tersedia
    os.makedirs("output", exist_ok=True)

    print("\n================================")
    print("       UJI STATISTIK REGRESI")
    print("================================")

    # =================================
    # 1. MEMBANGUN MODEL OLS
    # =================================

    X_ols = sm.add_constant(X_train)

    model_ols = sm.OLS(y_train, X_ols).fit()

    print("\n=== RINGKASAN REGRESI OLS ===")
    print(model_ols.summary())

    # =================================
    # 2. UJI F
    # =================================

    print("\n=== UJI F ===")

    print("F-statistic :", model_ols.fvalue)
    print("Prob (F-statistic):", model_ols.f_pvalue)

    if model_ols.f_pvalue < 0.05:
        print("Kesimpulan: Model signifikan secara statistik.")
    else:
        print("Kesimpulan: Model tidak signifikan secara statistik.")

    # =================================
    # 3. UJI T
    # =================================

    print("\n=== UJI T OLS ===")

    hasil_uji_t = pd.DataFrame({
        "Koefisien": model_ols.params,
        "t-statistic": model_ols.tvalues,
        "p-value": model_ols.pvalues
    })

    hasil_uji_t["Kesimpulan"] = hasil_uji_t["p-value"].apply(
        lambda p: "Signifikan" if p < 0.05 else "Tidak Signifikan"
    )

    print(hasil_uji_t)

    # =================================
    # 3B. UJI T ROBUST HC3
    # =================================

    print("\n=== UJI T ROBUST STANDARD ERRORS HC3 ===")

    robust_ols = model_ols.get_robustcov_results(cov_type="HC3")

    hasil_hc3 = pd.DataFrame({
        "Koefisien": robust_ols.params,
        "Std Error HC3": robust_ols.bse,
        "t-statistic HC3": robust_ols.tvalues,
        "p-value HC3": robust_ols.pvalues
    }, index=X_ols.columns)

    hasil_hc3["Kesimpulan"] = hasil_hc3["p-value HC3"].apply(
        lambda p: "Signifikan" if p < 0.05 else "Tidak Signifikan"
    )

    print(hasil_hc3.to_string())

    print("\n=== UJI F ROBUST HC3 ===")
    print("F-statistic:", robust_ols.fvalue)
    print("Prob (F-statistic):", robust_ols.f_pvalue)

    if robust_ols.f_pvalue < 0.05:
        print("Kesimpulan: Model signifikan secara simultan berdasarkan HC3.")
    else:
        print("Kesimpulan: Model tidak signifikan secara simultan berdasarkan HC3.")

    # =================================
    # 4. ADJUSTED R-SQUARED
    # =================================

    print("\n=== KOEFISIEN DETERMINASI ===")

    print("R-Squared:", model_ols.rsquared)
    print("Adjusted R-Squared:", model_ols.rsquared_adj)

    # =================================
    # 5. UJI MULTIKOLINEARITAS (VIF)
    # =================================

    print("\n=== UJI MULTIKOLINEARITAS (VIF) ===")

    vif_data = pd.DataFrame()

    vif_data["Variabel"] = X_train.columns

    vif_data["VIF"] = [
        variance_inflation_factor(
            X_train.values, i
        )
        for i in range(X_train.shape[1])
    ]

    print(vif_data.to_string(index=False))

    # =================================
    # 6. UJI HETEROSKEDASTISITAS
    # =================================

    print("\n=== UJI BREUSCH-PAGAN ===")

    bp_test = het_breuschpagan(
        model_ols.resid,
        model_ols.model.exog
    )

    bp_labels = [
        "LM Statistic",
        "LM-Test p-value",
        "F-Statistic",
        "F-Test p-value"
    ]

    for label, value in zip(bp_labels, bp_test):
        print(f"{label}: {value:.6f}")

    if bp_test[1] < 0.05:
        print("Kesimpulan: Terdapat indikasi heteroskedastisitas.")
    else:
        print("Kesimpulan: Tidak ditemukan indikasi heteroskedastisitas.")

    # =================================
    # 7. UJI NORMALITAS RESIDUAL
    # =================================

    print("\n=== UJI JARQUE-BERA ===")

    jb_stat, jb_pvalue, skew, kurtosis = jarque_bera(
        model_ols.resid
    )

    print("JB Statistic:", jb_stat)
    print("p-value:", jb_pvalue)
    print("Skewness:", skew)
    print("Kurtosis:", kurtosis)

    if jb_pvalue < 0.05:
        print("Kesimpulan: Residual tidak berdistribusi normal.")
    else:
        print("Kesimpulan: Tidak terdapat bukti yang cukup untuk menolak normalitas residual.")

    # =================================
    # 8. MENYIMPAN HASIL
    # =================================

    hasil_uji_t.to_csv(
        "output/hasil_uji_t.csv",
        index=True
    )

    hasil_hc3.to_csv(
        "output/hasil_uji_t_robust_hc3.csv",
        index=True
    )

    vif_data.to_csv(
        "output/hasil_vif.csv",
        index=False
    )

    with open("output/ringkasan_regresi.txt", "w") as file:
        file.write(model_ols.summary().as_text())

    with open("output/ringkasan_regresi_hc3.txt", "w") as file:
        file.write(robust_ols.summary().as_text())

    print("\nHasil statistik berhasil disimpan di folder output.")

    return model_ols
