# ---- Load Required Libraries ----
library(ggplot2)
library(dplyr)
library(reshape2)
library(corrplot)
library(igraph)
library(lubridate)
library(ggthemes)

# ---- Load Dataset ----
data <- read.csv("network_data.csv", header = TRUE, stringsAsFactors = FALSE)

# ---- Basic Overview ----
cat("Columns:\n")
print(colnames(data))
cat("\nSummary:\n")
print(summary(data))

# ===========================================
# 1️⃣ Correlation Heatmap (Numeric Columns)
# ===========================================
num_data <- data %>% select(where(is.numeric))

if (ncol(num_data) > 1) {
  corr_matrix <- cor(num_data, use = "complete.obs")
  corrplot(corr_matrix, method = "color", type = "upper",
           addCoef.col = "black", tl.col = "black", tl.srt = 45,
           title = "Correlation Heatmap of Numeric Features")
} else {
  cat("No numeric columns found for correlation plot.\n")
}

# ===========================================
# 2️⃣ Distribution Plots
# ===========================================

# Histogram for first numeric column
if (ncol(num_data) > 0) {
  num_col <- colnames(num_data)[1]
  ggplot(data, aes_string(x = num_col)) +
    geom_histogram(fill = "steelblue", bins = 30, alpha = 0.7) +
    theme_minimal() +
    labs(title = paste("Distribution of", num_col),
         x = num_col, y = "Frequency")
  
  # Boxplots for all numeric features
  melted <- melt(num_data)
  ggplot(melted, aes(x = variable, y = value, fill = variable)) +
    geom_boxplot(alpha = 0.7) +
    theme_minimal() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
    labs(title = "Boxplots of Numeric Columns", x = "Feature", y = "Value")
}

# ===========================================
# 3️⃣ Network Graph (if columns 'source' and 'target' exist)
# ===========================================
if (all(c("source", "target") %in% colnames(data))) {
  g <- graph_from_data_frame(data, directed = TRUE)
  plot(g,
       vertex.size = 10,
       vertex.label.cex = 0.8,
       vertex.color = "lightblue",
       edge.arrow.size = 0.3,
       main = "Network Graph Visualization")
} else {
  cat("No 'source' and 'target' columns found for network graph.\n")
}

# ===========================================
# 4️⃣ Time-Series Plot (if timestamp/date exists)
# ===========================================
date_cols <- grep("date|time|timestamp", tolower(colnames(data)), value = TRUE)
if (length(date_cols) > 0) {
  time_col <- date_cols[1]
  data[[time_col]] <- as_datetime(data[[time_col]], tz = "UTC")

  # Pick first numeric variable for trend
  if (ncol(num_data) > 0) {
    metric <- colnames(num_data)[1]
    ggplot(data, aes_string(x = time_col, y = metric)) +
      geom_line(color = "blue", size = 1) +
      theme_minimal() +
      labs(title = paste("Time Series of", metric),
           x = "Time", y = metric)
  }
} else {
  cat("No date/time column found for time-series plot.\n")
}
