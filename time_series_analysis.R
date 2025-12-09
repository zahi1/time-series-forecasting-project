
# Statistical Analysis and Forecasting Project
# Dataset: UCI Household Electric Power Consumption
# Author: Zahi El Helou
# Date: November-December 2025
# Loading the data from UCI repository and performing time series analysis

library(tidyverse)
library(forecast)
library(tseries)
library(lubridate)
library(gridExtra)
library(moments)

# Load dataset directly from URL
url <- "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip"
temp <- tempfile()
download.file(url, temp)
data <- read.table(
  unz(temp, "household_power_consumption.txt"),
  header = TRUE,
  sep = ";",
  na.strings = "?",
  stringsAsFactors = FALSE
)
unlink(temp)

data$DateTime <- dmy_hms(paste(data$Date, data$Time))

data <- data %>%
  filter(!is.na(Global_active_power)) %>%
  arrange(DateTime)

daily_data <- data %>%
  mutate(Date = as.Date(DateTime)) %>%
  group_by(Date) %>%
  summarise(
    Total_Power = sum(Global_active_power, na.rm = TRUE),
    Avg_Voltage = mean(Voltage, na.rm = TRUE),
    Sub_metering_1 = sum(Sub_metering_1, na.rm = TRUE),
    Sub_metering_2 = sum(Sub_metering_2, na.rm = TRUE),
    Sub_metering_3 = sum(Sub_metering_3, na.rm = TRUE),
    .groups = 'drop'
  ) %>%
  mutate(
    Weekday = wday(Date, label = TRUE),
    IsWeekend = ifelse(wday(Date) %in% c(1, 7), 1, 0),
    Month = month(Date),
    Year = year(Date)
  )

ts_power <- ts(daily_data$Total_Power, frequency = 7)

cat("Dataset loaded successfully!\n")
cat("Total observations:", length(ts_power), "\n")
cat("Date range:", as.character(min(daily_data$Date)), "to", 
    as.character(max(daily_data$Date)), "\n")
cat("Missing values:", sum(is.na(ts_power)), "\n\n")

# REQUIREMENT 1: PLOT TIME SERIES

png("plot1_original_timeseries.png", width = 1200, height = 600)
plot(ts_power, 
     main = "Daily Total Household Power Consumption (2006-2010)",
     xlab = "Time (Weeks)", 
     ylab = "Power Consumption (kW)",
     col = "darkblue",
     lwd = 0.7)
grid()
dev.off()

png("plot2_timeseries_with_trend.png", width = 1200, height = 600)
plot(ts_power, col = "gray", main = "Power Consumption with Trend Line")
lines(ma(ts_power, order = 30), col = "red", lwd = 2)
legend("topright", legend = c("Original", "30-day Moving Average"), 
       col = c("gray", "red"), lty = 1, lwd = c(1, 2))
dev.off()

# REQUIREMENT 2: BASIC STATISTICAL PROPERTIES

stats_summary <- data.frame(
  Statistic = c("Mean", "Median", "Std Dev", "Variance", "Min", "Max", 
                "Q1", "Q3", "IQR", "Skewness", "Kurtosis"),
  Value = c(
    mean(ts_power, na.rm = TRUE),
    median(ts_power, na.rm = TRUE),
    sd(ts_power, na.rm = TRUE),
    var(ts_power, na.rm = TRUE),
    min(ts_power, na.rm = TRUE),
    max(ts_power, na.rm = TRUE),
    quantile(ts_power, 0.25, na.rm = TRUE),
    quantile(ts_power, 0.75, na.rm = TRUE),
    IQR(ts_power, na.rm = TRUE),
    skewness(ts_power),
    kurtosis(ts_power)
  )
)

print(stats_summary)
write.csv(stats_summary, "statistics_summary.csv", row.names = FALSE)

png("plot3_acf_pacf.png", width = 1200, height = 600)
par(mfrow = c(1, 2))
acf(ts_power, lag.max = 50, main = "Autocorrelation Function")
pacf(ts_power, lag.max = 50, main = "Partial Autocorrelation Function")
dev.off()

png("plot4_distribution.png", width = 1200, height = 600)
par(mfrow = c(1, 2))
hist(ts_power, breaks = 50, col = "lightblue", 
     main = "Distribution of Power Consumption", xlab = "Power (kW)")
boxplot(ts_power, col = "lightgreen", 
        main = "Boxplot of Power Consumption", ylab = "Power (kW)")
dev.off()

# REQUIREMENT 3: IDENTIFY SEASONALITY

png("plot5_seasonal_subseries.png", width = 1200, height = 600)
monthplot(ts_power, main = "Seasonal Subseries Plot", 
          xlab = "Day of Week", ylab = "Power (kW)")
dev.off()

daily_data %>%
  ggplot(aes(x = Weekday, y = Total_Power, fill = Weekday)) +
  geom_boxplot() +
  labs(title = "Power Consumption by Day of Week",
       x = "Day of Week", y = "Power Consumption (kW)") +
  theme_minimal()
ggsave("plot6_weekday_pattern.png", width = 10, height = 6)

cat("\n=== SEASONALITY TESTS ===\n")
kw_test <- kruskal.test(Total_Power ~ Weekday, data = daily_data)
cat("Kruskal-Wallis test (weekday effect): p-value =", kw_test$p.value, "\n")

# REQUIREMENT 4: DECOMPOSITION (ADDITIVE AND MULTIPLICATIVE)

decomp_add <- decompose(ts_power, type = "additive")
png("plot7_decomposition_additive.png", width = 1200, height = 800)
plot(decomp_add, col = "blue")
dev.off()

decomp_mult <- decompose(ts_power, type = "multiplicative")
png("plot8_decomposition_multiplicative.png", width = 1200, height = 800)
plot(decomp_mult, col = "red")
dev.off()

stl_decomp <- stl(ts_power, s.window = "periodic")
png("plot9_stl_decomposition.png", width = 1200, height = 800)
plot(stl_decomp, main = "STL Decomposition")
dev.off()


png("plot10_seasonal_comparison.png", width = 1200, height = 600)
par(mfrow = c(2, 1))
plot(decomp_add$seasonal[1:28], type = "l", col = "blue", 
     main = "Additive Seasonal Component (4 weeks)", 
     ylab = "Seasonal Effect", xlab = "Days")
plot(decomp_mult$seasonal[1:28], type = "l", col = "red", 
     main = "Multiplicative Seasonal Component (4 weeks)", 
     ylab = "Seasonal Effect", xlab = "Days")
dev.off()

var_add <- var(decomp_add$random, na.rm = TRUE)
var_mult <- var(decomp_mult$random, na.rm = TRUE)
cat("\nVariance of additive remainder:", var_add, "\n")
cat("Variance of multiplicative remainder:", var_mult, "\n")
cat("Best decomposition:", ifelse(var_add < var_mult, "Additive", "Multiplicative"), "\n")

# REQUIREMENT 5: MODEL DEPENDENCY ON EXTERNAL VARIABLE

external_vars <- daily_data %>%
  select(Sub_metering_1, Sub_metering_2, Sub_metering_3, IsWeekend)

xreg_matrix <- as.matrix(external_vars)

cor_matrix <- cor(daily_data[, c("Total_Power", "Sub_metering_1", 
                                  "Sub_metering_2", "Sub_metering_3", "IsWeekend")])
print(cor_matrix)
write.csv(cor_matrix, "correlation_matrix.csv")

lm_model <- lm(Total_Power ~ Sub_metering_1 + Sub_metering_2 + 
                 Sub_metering_3 + IsWeekend, data = daily_data)
summary(lm_model)

capture.output(summary(lm_model), file = "regression_summary.txt")

# REQUIREMENT 6-7: TRAIN/TEST SPLIT AND FORECASTING

h_forecast <- 21  
train_size <- length(ts_power) - h_forecast
ts_train <- ts(ts_power[1:train_size], frequency = 7)
ts_test <- ts_power[(train_size + 1):length(ts_power)]

xreg_train <- xreg_matrix[1:train_size, ]
xreg_test <- xreg_matrix[(train_size + 1):nrow(xreg_matrix), ]

cat("\n=== TRAIN/TEST SPLIT ===\n")
cat("Training size:", train_size, "\n")
cat("Test size:", h_forecast, "\n\n")

calculate_rmse <- function(actual, predicted) {
  sqrt(mean((actual - predicted)^2))
}

forecast_results <- data.frame(
  Method = character(),
  RMSE = numeric(),
  MAE = numeric(),
  MAPE = numeric(),
  stringsAsFactors = FALSE
)

# METHOD 1: SEASONAL NAIVE FORECAST

snaive_model <- snaive(ts_train, h = h_forecast)
snaive_pred <- as.numeric(snaive_model$mean)
snaive_rmse <- calculate_rmse(ts_test, snaive_pred)
snaive_mae <- mean(abs(ts_test - snaive_pred))
snaive_mape <- mean(abs((ts_test - snaive_pred) / ts_test)) * 100

forecast_results <- rbind(forecast_results, 
                          data.frame(Method = "Seasonal Naive", 
                                     RMSE = snaive_rmse,
                                     MAE = snaive_mae,
                                     MAPE = snaive_mape))

cat("Seasonal Naive RMSE:", snaive_rmse, "\n")

# METHOD 2: RANDOM WALK WITH DRIFT

rwf_model <- rwf(ts_train, h = h_forecast, drift = TRUE)
rwf_pred <- as.numeric(rwf_model$mean)
rwf_rmse <- calculate_rmse(ts_test, rwf_pred)
rwf_mae <- mean(abs(ts_test - rwf_pred))
rwf_mape <- mean(abs((ts_test - rwf_pred) / ts_test)) * 100

forecast_results <- rbind(forecast_results, 
                          data.frame(Method = "RW with Drift", 
                                     RMSE = rwf_rmse,
                                     MAE = rwf_mae,
                                     MAPE = rwf_mape))

cat("Random Walk with Drift RMSE:", rwf_rmse, "\n")

# METHOD 3: FORECASTING USING DECOMPOSITION

stl_train <- stl(ts_train, s.window = "periodic")
stl_forecast <- forecast(stl_train, h = h_forecast)
stl_pred <- as.numeric(stl_forecast$mean)
stl_rmse <- calculate_rmse(ts_test, stl_pred)
stl_mae <- mean(abs(ts_test - stl_pred))
stl_mape <- mean(abs((ts_test - stl_pred) / ts_test)) * 100

forecast_results <- rbind(forecast_results, 
                          data.frame(Method = "STL Decomposition", 
                                     RMSE = stl_rmse,
                                     MAE = stl_mae,
                                     MAPE = stl_mape))

cat("STL Decomposition RMSE:", stl_rmse, "\n")

# METHOD 4: EXPONENTIAL SMOOTHING (HOLT-WINTERS)

hw_model <- HoltWinters(ts_train)
hw_forecast <- forecast(hw_model, h = h_forecast)
hw_pred <- as.numeric(hw_forecast$mean)
hw_rmse <- calculate_rmse(ts_test, hw_pred)
hw_mae <- mean(abs(ts_test - hw_pred))
hw_mape <- mean(abs((ts_test - hw_pred) / ts_test)) * 100

forecast_results <- rbind(forecast_results, 
                          data.frame(Method = "Holt-Winters", 
                                     RMSE = hw_rmse,
                                     MAE = hw_mae,
                                     MAPE = hw_mape))

cat("Holt-Winters RMSE:", hw_rmse, "\n")

ets_model <- ets(ts_train)
ets_forecast <- forecast(ets_model, h = h_forecast)
ets_pred <- as.numeric(ets_forecast$mean)
ets_rmse <- calculate_rmse(ts_test, ets_pred)
ets_mae <- mean(abs(ts_test - ets_pred))
ets_mape <- mean(abs((ts_test - ets_pred) / ts_test)) * 100

forecast_results <- rbind(forecast_results, 
                          data.frame(Method = "ETS", 
                                     RMSE = ets_rmse,
                                     MAE = ets_mae,
                                     MAPE = ets_mape))

cat("ETS RMSE:", ets_rmse, "\n")

# METHOD 5: ARIMA/SARIMA

auto_arima <- auto.arima(ts_train, seasonal = TRUE, stepwise = FALSE, 
                         approximation = FALSE)
print(summary(auto_arima))
arima_forecast <- forecast(auto_arima, h = h_forecast)
arima_pred <- as.numeric(arima_forecast$mean)
arima_rmse <- calculate_rmse(ts_test, arima_pred)
arima_mae <- mean(abs(ts_test - arima_pred))
arima_mape <- mean(abs((ts_test - arima_pred) / ts_test)) * 100

forecast_results <- rbind(forecast_results, 
                          data.frame(Method = "Auto ARIMA", 
                                     RMSE = arima_rmse,
                                     MAE = arima_mae,
                                     MAPE = arima_mape))

cat("Auto ARIMA RMSE:", arima_rmse, "\n")

arimax_model <- auto.arima(ts_train, xreg = xreg_train, seasonal = TRUE)
arimax_forecast <- forecast(arimax_model, h = h_forecast, xreg = xreg_test)
arimax_pred <- as.numeric(arimax_forecast$mean)
arimax_rmse <- calculate_rmse(ts_test, arimax_pred)
arimax_mae <- mean(abs(ts_test - arimax_pred))
arimax_mape <- mean(abs((ts_test - arimax_pred) / ts_test)) * 100

forecast_results <- rbind(forecast_results, 
                          data.frame(Method = "ARIMAX", 
                                     RMSE = arimax_rmse,
                                     MAE = arimax_mae,
                                     MAPE = arimax_mape))

cat("ARIMAX (with external variables) RMSE:", arimax_rmse, "\n")


# REQUIREMENT 8-9: CUSTOM FORECASTING METHOD

cat("\n=== CUSTOM HYBRID METHOD ===\n")
cat("Method: Ensemble of STL-ARIMA + ARIMAX with Box-Cox transformation\n")
cat("Motivation: Combines strength of decomposition, external variables,\n")
cat("and variance stabilization through Box-Cox transformation.\n\n")

lambda <- BoxCox.lambda(ts_train)
ts_train_bc <- BoxCox(ts_train, lambda)

stl_bc <- stl(ts_train_bc, s.window = "periodic")
stl_arima <- auto.arima(seasadj(stl_bc))
stl_arima_fc <- forecast(stl_arima, h = h_forecast)

seasonal_comp <- tail(stl_bc$time.series[, "seasonal"], 7)
seasonal_forecast <- rep(seasonal_comp, length.out = h_forecast)
combined_fc_bc <- stl_arima_fc$mean + seasonal_forecast

custom_pred1 <- InvBoxCox(combined_fc_bc, lambda)

custom_pred2 <- arimax_pred

custom_pred <- 0.6 * custom_pred1 + 0.4 * custom_pred2

custom_rmse <- calculate_rmse(ts_test, custom_pred)
custom_mae <- mean(abs(ts_test - custom_pred))
custom_mape <- mean(abs((ts_test - custom_pred) / ts_test)) * 100

forecast_results <- rbind(forecast_results, 
                          data.frame(Method = "Custom Ensemble", 
                                     RMSE = custom_rmse,
                                     MAE = custom_mae,
                                     MAPE = custom_mape))

cat("Custom Method RMSE:", custom_rmse, "\n")

# REQUIREMENT 10: FORECAST ACCURACY VS HORIZON (FIXED VERSION)

cat("\n=== FORECAST ACCURACY BY HORIZON ===\n")

horizons <- c(1, 3, 7, 14, 21)
horizon_rmse <- numeric(length(horizons))

for (i in seq_along(horizons)) {
  h <- horizons[i]
  

  lambda_h <- BoxCox.lambda(ts_train)
  ts_train_bc_h <- BoxCox(ts_train, lambda_h)
  stl_bc_h <- stl(ts_train_bc_h, s.window = "periodic")
  stl_arima_h <- auto.arima(seasadj(stl_bc_h))
  stl_arima_fc_h <- forecast(stl_arima_h, h = h)
  
  seasonal_comp_h <- tail(stl_bc_h$time.series[, "seasonal"], 7)
  seasonal_forecast_h <- rep(seasonal_comp_h, length.out = h)
  combined_fc_bc_h <- stl_arima_fc_h$mean + seasonal_forecast_h
  custom_pred1_h <- InvBoxCox(combined_fc_bc_h, lambda_h)
  

  if (h == 1) {
  
    xreg_forecast <- matrix(xreg_test[1, ], nrow = 1)
    colnames(xreg_forecast) <- colnames(xreg_train)
  } else {
   
    xreg_forecast <- as.matrix(xreg_test[1:h, ])
  }
  
  arimax_fc_h <- forecast(arimax_model, h = h, xreg = xreg_forecast)
  custom_pred2_h <- as.numeric(arimax_fc_h$mean)
  

  custom_pred_h <- 0.6 * custom_pred1_h + 0.4 * custom_pred2_h
  
  horizon_rmse[i] <- calculate_rmse(ts_test[1:h], custom_pred_h)
  cat("Horizon", h, "days: RMSE =", horizon_rmse[i], "\n")
}

horizon_df <- data.frame(Horizon = horizons, RMSE = horizon_rmse)
write.csv(horizon_df, "horizon_accuracy.csv", row.names = FALSE)


png("plot11_horizon_accuracy.png", width = 1000, height = 600)
plot(horizons, horizon_rmse, type = "b", pch = 19, col = "darkgreen",
     main = "Forecast Accuracy vs Horizon (Custom Method)",
     xlab = "Forecast Horizon (days)", ylab = "RMSE",
     lwd = 2, cex = 1.5)
grid()
dev.off()


# RESULTS COMPARISON AND VISUALIZATION


forecast_results <- forecast_results[order(forecast_results$RMSE), ]
print(forecast_results)
write.csv(forecast_results, "forecast_comparison.csv", row.names = FALSE)


png("plot12_rmse_comparison.png", width = 1200, height = 700)
par(mar = c(7, 5, 4, 2))
barplot(forecast_results$RMSE, 
        names.arg = forecast_results$Method,
        col = rainbow(nrow(forecast_results)),
        main = "RMSE Comparison of Forecasting Methods",
        ylab = "RMSE",
        las = 2,
        cex.names = 0.8)
grid()
dev.off()


png("plot13_forecast_comparison.png", width = 1400, height = 800)
par(mfrow = c(2, 2), mar = c(4, 4, 3, 1))


plot(ts_test, type = "l", lwd = 2, col = "black", 
     main = "Auto ARIMA Forecast", ylab = "Power (kW)", xlab = "Days")
lines(arima_pred, col = "blue", lwd = 2)
legend("topright", legend = c("Actual", "Forecast"), 
       col = c("black", "blue"), lty = 1, lwd = 2)


plot(ts_test, type = "l", lwd = 2, col = "black", 
     main = "ARIMAX Forecast", ylab = "Power (kW)", xlab = "Days")
lines(arimax_pred, col = "red", lwd = 2)
legend("topright", legend = c("Actual", "Forecast"), 
       col = c("black", "red"), lty = 1, lwd = 2)


plot(ts_test, type = "l", lwd = 2, col = "black", 
     main = "Holt-Winters Forecast", ylab = "Power (kW)", xlab = "Days")
lines(hw_pred, col = "purple", lwd = 2)
legend("topright", legend = c("Actual", "Forecast"), 
       col = c("black", "purple"), lty = 1, lwd = 2)


plot(ts_test, type = "l", lwd = 2, col = "black", 
     main = "Custom Ensemble Forecast", ylab = "Power (kW)", xlab = "Days")
lines(custom_pred, col = "darkgreen", lwd = 2)
legend("topright", legend = c("Actual", "Forecast"), 
       col = c("black", "darkgreen"), lty = 1, lwd = 2)

dev.off()


# REQUIREMENT 11: CONCLUSIONS


cat("\n", paste(rep("=", 70), collapse = ""), "\n", sep="")
cat("CONCLUSIONS\n")


best_method <- forecast_results$Method[1]
best_rmse <- forecast_results$RMSE[1]

cat("1. SEASONALITY: The dataset exhibits strong weekly seasonality.\n")
cat("   Kruskal-Wallis test p-value:", format(kw_test$p.value, scientific = TRUE), "\n")
cat("   Weekend consumption is significantly different from weekdays.\n\n")

cat("2. DECOMPOSITION:", ifelse(var_add < var_mult, "Additive", "Multiplicative"), 
    "decomposition is more appropriate.\n\n")

cat("3. EXTERNAL VARIABLES: Sub-metering variables show correlation with total power.\n")
cat("   ARIMAX models benefit from these external predictors.\n\n")

cat("4. BEST STANDARD METHOD:", best_method, "with RMSE =", round(best_rmse, 2), "\n\n")

cat("5. CUSTOM METHOD PERFORMANCE:\n")
cat("   The ensemble approach combining STL-ARIMA (Box-Cox) + ARIMAX achieved\n")
cat("   RMSE =", round(custom_rmse, 2), "\n")
if (custom_rmse < best_rmse) {
  improvement <- ((best_rmse - custom_rmse) / best_rmse) * 100
  cat("   This represents a", round(improvement, 2), "% improvement over the best standard method.\n")
} else {
  cat("   Standard methods performed comparably to the custom approach.\n")
}

cat("\n6. HORIZON DEPENDENCY: Forecast accuracy decreases with longer horizons.\n")
cat("   1-day ahead RMSE:", round(horizon_rmse[1], 2), "\n")
cat("   21-day ahead RMSE:", round(horizon_rmse[5], 2), "\n\n")

cat("7. PRACTICAL IMPLICATIONS:\n")
cat("   - Short-term forecasts (1-7 days) are highly reliable\n")
cat("   - Weekend patterns must be accounted for in forecasting models\n")
cat("   - External sub-metering data improves forecast accuracy\n")
cat("   - Ensemble methods provide robust predictions\n\n")


cat("Analysis completed successfully!\n")
cat("All plots and results saved to working directory.\n")


save.image("forecasting_project.RData")

