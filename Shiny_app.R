# Load required libraries
library(shiny)         # For building the web application
library(caret)         # For preprocessing and model evaluation
library(RANN)          # Required for KNN imputation
library(randomForest)  # For training Random Forest models
library(glmnet)        # For LASSO regression
library(Metrics)       # For evaluation metrics like MAE

# Load and preprocess dataset
data <- read.csv("DS_CPDATASET.csv")

# Remove irrelevant or identifier columns to avoid noise
data <- data[, !names(data) %in% c("scheme_name", "fund_manager", "amc_name")]

# Convert selected categorical columns to factor
categorical_columns <- c("risk_level", "rating", "category", "sub_category")
data[categorical_columns] <- lapply(data[categorical_columns], as.factor)

# Define numeric columns with potential text values
numeric_columns <- c("sortino", "alpha", "sd", "beta", "sharpe")

# Function to clean and convert these columns to numeric
convert_to_numeric <- function(column) {
  column <- as.character(column)
  column[!grepl("^-?[0-9.]+$", column)] <- NA  # Replace non-numeric strings with NA
  column <- as.numeric(column)
  column[is.na(column)] <- median(column, na.rm = TRUE)  # Fill NA with median
  return(column)
}

# Apply cleaning function to relevant columns
data[numeric_columns] <- lapply(data[numeric_columns], convert_to_numeric)

# Separate numeric and non-numeric columns
numeric_data <- data[, sapply(data, is.numeric)]
non_numeric_data <- data[, !sapply(data, is.numeric)]

# Apply KNN imputation and standardization on numeric columns
set.seed(123)
preprocess <- preProcess(numeric_data, method = c("center", "scale", "knnImpute"))
imputed_numeric <- predict(preprocess, newdata = numeric_data)

# Revert imputed values back to original scale
for (col in names(imputed_numeric)) {
  mean_val <- preprocess$mean[[col]]
  std_val <- preprocess$std[[col]]
  if (!is.null(mean_val) && !is.null(std_val)) {
    imputed_numeric[[col]] <- imputed_numeric[[col]] * std_val + mean_val
  }
}

# Combine imputed numeric data and original non-numeric data
data <- cbind(imputed_numeric, non_numeric_data)

# One-hot encoding for categorical features
dummies <- dummyVars(" ~ .", data = data)
data <- predict(dummies, newdata = data)
data <- as.data.frame(data)

# Train-test split (80% training, 20% testing)
set.seed(123)
train_index <- sample(1:nrow(data), 0.8 * nrow(data))
train_data <- data[train_index, ]
test_data <- data[-train_index, ]

# LASSO feature selection to reduce dimensionality
outcome_col <- "returns_5yr"
predictor_cols <- setdiff(names(data), outcome_col)
x_train <- as.matrix(train_data[, predictor_cols])
y_train <- train_data[[outcome_col]]

# Perform cross-validated LASSO regression
lasso_cv <- cv.glmnet(x_train, y_train, alpha = 1, family = "gaussian")
best_lambda <- lasso_cv$lambda.min
lasso_model <- glmnet(x_train, y_train, alpha = 1, lambda = best_lambda)

# Extract selected features from LASSO model (excluding intercept)
selected_features <- rownames(coef(lasso_model))[coef(lasso_model)[, 1] != 0]
selected_features <- setdiff(selected_features, "(Intercept)")
selected_features <- make.names(selected_features)
selected_features <- selected_features[selected_features %in% names(train_data)]

# Train Random Forest model using selected features
formula_str <- paste(outcome_col, "~", paste(sprintf("`%s`", selected_features), collapse = " + "))
rf_model <- randomForest(
  as.formula(formula_str),
  data = train_data,
  ntree = 1500,                                # Number of trees
  mtry = log2(length(selected_features)) + 2,  # Number of variables tried at each split
  nodesize = 3,                                # Minimum size of terminal nodes
  importance = TRUE                            # Compute variable importance
)

# Function to calculate evaluation metrics
evaluate_model <- function(actual, predicted) {
  rmse <- RMSE(actual, predicted)
  r_squared <- R2(predicted, actual)
  mae <- MAE(actual, predicted)
  return(c(RMSE = round(rmse, 4), R_squared = round(r_squared, 4), MAE = round(mae, 4)))
}

# Predict on test set using trained RF model and evaluate
rf_pred <- predict(rf_model, test_data)
rf_metrics <- evaluate_model(test_data[[outcome_col]], rf_pred)

# =========================
#        SHINY APP
# =========================

# UI layout
ui <- fluidPage(
  titlePanel("Mutual Fund 5-Year Return Predictor"),
  sidebarLayout(
    sidebarPanel(
      h4("Enter Feature Values"),
      # Dynamically create numeric inputs for each selected feature
      lapply(selected_features, function(feat) {
        numericInput(inputId = feat, label = feat, value = 0)
      }),
      actionButton("predict_btn", "Predict 5-Year Return")
    ),
    mainPanel(
      h4("Predicted 5-Year Return:"),
      verbatimTextOutput("prediction_output"),
      h4("Model Metrics:"),
      verbatimTextOutput("metrics_output"),
      h4("Sample Actual vs Predicted:"),
      tableOutput("actual_pred_table")
    )
  )
)

# Server logic
server <- function(input, output) {
  
  # Reactively collect input values when predict button is clicked
  input_values <- eventReactive(input$predict_btn, {
    sapply(selected_features, function(feat) input[[feat]])
  })
  
  # Display prediction
  output$prediction_output <- renderPrint({
    req(input$predict_btn)
    new_df <- as.data.frame(t(input_values()))
    colnames(new_df) <- selected_features
    pred <- predict(rf_model, newdata = new_df)
    round(pred, 4)
  })
  
  # Display model evaluation metrics
  output$metrics_output <- renderPrint({
    rf_metrics
  })
  
  # Display first 10 actual vs predicted values
  output$actual_pred_table <- renderTable({
    head(data.frame(
      Actual = round(test_data[[outcome_col]], 4),
      Predicted = round(rf_pred, 4)
    ), 10)
  })
}

# Run the Shiny App
shinyApp(ui = ui, server = server)
