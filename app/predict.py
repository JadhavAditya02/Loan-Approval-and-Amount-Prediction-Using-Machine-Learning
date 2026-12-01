def two_stage_predict(cls, reg, applicant_df):
    proba = cls.predict_proba(applicant_df)
    preds = cls.predict(applicant_df)

    # Dynamically find index of class 1 (Approved)
    approved_idx = list(cls.classes_).index(1)
    results = []

    for i in range(len(applicant_df)):
        approved = int(preds[i])
        approved_proba = float(proba[i, approved_idx])

        reg_pred = None
        if approved == 1:
            row_df = applicant_df.iloc[[i]].copy()
            # Keep 'Approved' spelled accurately in case old .pkl expects it;
            # new .pkl with remainder='drop' will safely ignore it
            row_df["loan_status"] = "Approved"
            reg_features = row_df.drop(columns=["loan_amount"], errors="ignore")
            reg_pred = float(reg.predict(reg_features)[0])

        results.append({
            "approved": approved,
            "approved_prob": approved_proba,
            "reg_pred": reg_pred
        })

    return results
