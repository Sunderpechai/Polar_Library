import polars as pl

# ================================
# 1. LOAD DATA
# ================================
df = pl.read_csv("raw.csv")

print("\n--- DATA ---")
print(df)

# ================================
# 2. VIEW DATA
# ================================
print("\n--- HEAD ---")
print(df.head())

print("\n--- TAIL ---")
print(df.tail())

print("\n--- RANDOM SAMPLE ---")
print(df.sample(5))

# ================================
# 3. STRUCTURE
# ================================
print("\n--- SHAPE ---")
print(df.shape)

print("\n--- COLUMNS ---")
print(df.columns)

print("\n--- DATA TYPES ---")
print(df.dtypes)

# ================================
# 4. SUMMARY
# ================================
print("\n--- DESCRIBE ---")
print(df.describe())

# ================================
# 5. SELECT COLUMNS
# ================================
print("\n--- SELECT ONE COLUMN ---")
print(df.select(df.columns[0]))

print("\n--- SELECT MULTIPLE ---")
print(df.select(df.columns[:2]))

# ================================
# 6. FILTER DATA
# ================================
print("\n--- FILTER (Example: > 50) ---")
col = df.columns[1]
print(df.filter(pl.col(col) > 50))

# ================================
# 7. ADD NEW COLUMN
# ================================
num_cols = [c for c, d in zip(df.columns, df.dtypes) if d in [pl.Int64, pl.Float64]]

if len(num_cols) >= 2:
    df = df.with_columns(
        (pl.col(num_cols[0]) + pl.col(num_cols[1])).alias("Total")
    )
    print("\n--- NEW COLUMN ADDED ---")
    print(df)

# ================================
# 8. SORT
# ================================
print("\n--- SORT ---")
print(df.sort(df.columns[1]))

# ================================
# 9. MISSING VALUES
# ================================
print("\n--- NULL COUNT ---")
print(df.null_count())

print("\n--- FILL NULL ---")
df = df.fill_null(0)
print(df)

# ================================
# 10. GROUP BY
# ================================
if len(num_cols) >= 1:
    print("\n--- GROUP BY FIRST COLUMN ---")
    print(df.group_by(df.columns[0]).mean())

# ================================
# 11. UNIQUE VALUES
# ================================
print("\n--- UNIQUE ---")
print(df.select(pl.col(df.columns[0]).unique()))

# ================================
# 12. RENAME COLUMN
# ================================
df = df.rename({df.columns[0]: "Renamed_Column"})
print("\n--- RENAMED ---")
print(df)

# ================================
# 13. REMOVE DUPLICATES
# ================================
print("\n--- REMOVE DUPLICATES ---")
print(df.unique())

# ================================
# 14. CORRELATION
# ================================
# ================================
# 14. CORRELATION
# ================================
print("\n--- CORRELATION MATRIX ---")

numeric_cols = [c for c, d in zip(df.columns, df.dtypes) 
                if d in [pl.Int64, pl.Float64]]

if len(numeric_cols) >= 2:
    print(df.select(numeric_cols).corr())



# ================================
# 15. EXPORT CLEAN DATA
# ================================
df.write_csv("cleaned_output.csv")

print("\n✅ PRACTICE COMPLETED")
