Hi Dickson,

I've reviewed the revised manuscript and identified a few experimental issues that still need checking. I'll handle the theoretical sections, reviewer responses, writing and formatting. Could you please focus on the following?

1. Hyperparameter tuning and data leakage (Reviewer 2, Comment 2)

• Confirm that Random Forest, XGBoost and the hybrid's XGBoost stage were tuned using only the initial 1980–2000 training window, with no 2001–2024 test observations used.
• Check that early stopping, cross-validation and ARIMA residual generation also exclude future observations.
• Confirm whether hyperparameters were fixed after the initial window or retuned at each forecast origin. The manuscript currently describets both procedures.
2. Corrected RMSE and MAE results (Tables 5 and 6)

• Verify the revised RMSE and MAE values for all nine methods across (h=1)–(4).
• Confirm which values are final, particularly for ARIMA+XGBoost, ARIMAX, Random Forest and XGBoost.
• Please share the final prediction outputs so we can generate consistent tables and figures.
3. Weather-climatology experiment (Reviewer 2, Comment 4)

• Confirm that the climatology forecasts use only the historical mean available at each forecast origin.
• Complete the missing Prophet experiment under climatology covariates, or explain why it cannot be included.
• Check how the three binary event indicators are handled when future covariates are forecast.
• If possible, compare ARIMA and climatology directly on their weather-forecast errors, not only downstream yield RMSE.
4. Oracle experiment (Reviewer 1, Comment 2; Table 9)

• There are conflicting RMSE values for Random Forest, XGBoost and ARIMAX under climatology and observed future covariates.
• Please verify all three conditions: ARIMA-forecasted covariates (Std), historical-mean covariates (Clim) and observed covariates (Oracle).
• Investigate why the hybrid's RMSE increases sharply with observed future weather, checking feature alignment, residual construction and second-stage predictions.
5. Diebold–Mariano tests (Reviewer 1, Comment 3; Table 7)

• Recalculate or verify the DM tests using the final corrected forecast errors.
• Check both squared-error and absolute-error loss, the HLN correction and Bonferroni-adjusted results.
• Confirm the smallest (p)-value among Prophet, ARIMA and the hybrid, as the manuscript currently reports both 0.10 and 0.14.
6. Weather and yield data alignment

• Please confirm that autumn and winter weather are assigned to the correct wheat harvest year.
• Check that the same original weather dataset was used consistently across all corrected experiments.
Once these are completed, could you please share the final scripts/notebook, prediction outputs and corrected results tables? I'll then consolidate the manuscript, remove the old results and address the remaining reviewer comments.

Thanks

 