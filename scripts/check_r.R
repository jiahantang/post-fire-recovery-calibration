p <- c("cmprsk","riskRegression","randomForestSRC","survival")
print(R.version.string)
print(setNames(p %in% rownames(installed.packages()), p))
print(sapply(p, requireNamespace, quietly=TRUE))
