# install.packages(c("readr", "dtw", "changepoint", "ggplot2", "gridExtra"))

# Load required libraries
library(readr)       # For reading CSV files
library(dtw)         # For Dynamic Time Warping (alignment)
library(changepoint) # For change point detection
library(ggplot2)     # For visualization
library(gridExtra)   # For arranging plots

# ============================================
# (1) Import data and create vectors
# ============================================

# Choose the joint angle to compare (must be a numeric column name from your CSV)
joint <- "right_elbow_angle"

# --- Option A: compare the SAME joint across TWO videos (recommended for form analysis) ---
good <- read.csv("football_good_form_1_pose.csv", header = TRUE)
bad  <- read.csv("football_good_form_16_pose.csv", header = TRUE)

x <- good[[joint]]   # reference (good form)
y <- bad[[joint]]    # subject  (bad form)

# --- Option B: only one CSV available, compare two joints in the same clip ---
# data <- read.csv("football_bad_form_3_pose.csv", header = TRUE)
# x <- data[["right_elbow_angle"]]
# y <- data[["left_elbow_angle"]]

# Check lengths
cat("Length of x:", length(x), "\n")
cat("Length of y:", length(y), "\n")

# Check for NAs
cat("\nNAs in x:", sum(is.na(x)), "\n")
cat("NAs in y:", sum(is.na(y)), "\n")

# Remove NAs from each vector separately
x <- x[!is.na(x)]
y <- y[!is.na(y)]

# Safety check before DTW
if (length(x) < 2 || length(y) < 2) {
  stop("One of the vectors is too short after NA removal. Check column names / data.")
}

# ============================================
# (2) Align x and y using Dynamic Time Warping (DTW)
# ============================================

alignment <- dtw(x, y, keep = TRUE)

x_aligned <- x[alignment$index1]
y_aligned <- y[alignment$index2]
aligned_indices <- 1:length(x_aligned)

cat("\n--- Alignment Results ---\n")
cat("DTW distance:", alignment$distance, "\n")
cat("Alignment path length:", length(alignment$index1), "\n")

# Visualize the alignment
par(mfrow = c(2, 1))
plot(x, type = "l", col = "blue", main = "Original Curves",
     xlab = "Time", ylab = "Value", ylim = range(c(x, y)))
lines(y, col = "red")
legend("topright", legend = c("x", "y"), col = c("blue", "red"), lty = 1)

plot(aligned_indices, x_aligned, type = "l", col = "blue",
     main = "Aligned Curves (DTW)", xlab = "Aligned Time", ylab = "Value",
     ylim = range(c(x_aligned, y_aligned)))
lines(aligned_indices, y_aligned, col = "red")
legend("topright", legend = c("x_aligned", "y_aligned"),
       col = c("blue", "red"), lty = 1)

# ============================================
# (3) Detect change points for significant differences
# ============================================

difference <- x_aligned - y_aligned

cp_mean <- cpt.mean(difference, method = "PELT")
change_points_mean <- cpts(cp_mean)

cp_var <- cpt.var(difference, method = "PELT")
change_points_var <- cpts(cp_var)

cp_meanvar <- cpt.meanvar(difference, method = "PELT")
change_points_meanvar <- cpts(cp_meanvar)

threshold <- 2 * sd(difference)  # 2 standard deviations
significant_diffs <- which(abs(difference) > threshold)

cat("\n--- Change Point Detection Results ---\n")
cat("Change points in mean:", change_points_mean, "\n")
cat("Change points in variance:", change_points_var, "\n")
cat("Change points in mean+variance:", change_points_meanvar, "\n")
cat("Indices where |difference| >", round(threshold, 3), ":",
    length(significant_diffs), "points\n")

# Visualize differences and change points
par(mfrow = c(2, 1))
plot(difference, type = "l", main = "Difference between aligned curves",
     xlab = "Aligned Index", ylab = "Difference")
abline(h = threshold, col = "red", lty = 2)
abline(h = -threshold, col = "red", lty = 2)
abline(h = 0, col = "blue", lty = 1)
if (length(change_points_mean) > 0) {
  abline(v = change_points_mean, col = "green", lty = 3)
  legend("topright", legend = "Change points (mean)", col = "green", lty = 3)
}

plot(aligned_indices, x_aligned, type = "l", col = "blue",
     main = "Aligned curves with significant difference regions",
     xlab = "Aligned Index", ylab = "Value",
     ylim = range(c(x_aligned, y_aligned)))
lines(aligned_indices, y_aligned, col = "red")
if (length(significant_diffs) > 0) {
  for (i in significant_diffs) {
    rect(i - 0.5, min(c(x_aligned, y_aligned)), i + 0.5,
         max(c(x_aligned, y_aligned)), col = rgb(1, 0, 0, 0.1), border = NA)
  }
}
legend("topright", legend = c("x_aligned", "y_aligned", "Significant diff"),
       col = c("blue", "red", "pink"), lty = c(1, 1, NA), fill = c(NA, NA, "pink"))

# ============================================
# (4) Calculate similarity between x and y (0 to 1 scale)
# ============================================

dtw_similarity <- 1 / (1 + alignment$distance / length(alignment$index1))

correlation <- cor(x_aligned, y_aligned)
cor_similarity <- (correlation + 1) / 2

ccf_result <- ccf(x, y, plot = FALSE, lag.max = floor(min(length(x), length(y)) / 2))
max_cross_corr <- max(ccf_result$acf)
cross_corr_similarity <- (max_cross_corr + 1) / 2

mse <- mean((x_aligned - y_aligned)^2)
max_possible_mse <- max(var(x_aligned), var(y_aligned)) * 2
mse_similarity <- 1 - min(mse / max_possible_mse, 1)

cosine_sim <- sum(x_aligned * y_aligned) /
              (sqrt(sum(x_aligned^2)) * sqrt(sum(y_aligned^2)))
cosine_similarity <- (cosine_sim + 1) / 2

combined_similarity <- mean(c(dtw_similarity, cor_similarity,
                              cross_corr_similarity, mse_similarity,
                              cosine_similarity))

cat("\n--- Similarity Scores (0=not similar, 1=perfectly aligned) ---\n")
cat("DTW-based similarity:", round(dtw_similarity, 4), "\n")
cat("Correlation-based similarity:", round(cor_similarity, 4), "\n")
cat("Cross-correlation similarity:", round(cross_corr_similarity, 4), "\n")
cat("MSE-based similarity:", round(mse_similarity, 4), "\n")
cat("Cosine similarity:", round(cosine_similarity, 4), "\n")
cat("\nCombined similarity score:", round(combined_similarity, 4), "\n")

similarity_report <- data.frame(
  Method = c("DTW-based", "Correlation-based", "Cross-correlation",
             "MSE-based", "Cosine similarity", "Combined"),
  Score = c(dtw_similarity, cor_similarity, cross_corr_similarity,
            mse_similarity, cosine_similarity, combined_similarity)
)

print(similarity_report)