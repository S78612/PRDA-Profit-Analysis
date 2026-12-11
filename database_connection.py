
import mysql.connector
import pandas as pd

print("PRDA - 01 PROFIT ANALYSIS")
print("-------------------------")
print("Connecting to Database...")

password = input("Enter Database Password: ")

try:
    conn = mysql.connector.connect(
        host="18.136.157.135",
        port=3306,
        user="dm_team5",
        password=password,
        database="project_profit_analysis",
        connection_timeout=15
    )

    print("\nDatabase Connected Successfully!")

    query = "SELECT * FROM startup"

    df = pd.read_sql_query(query, conn)

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nTotal Records:", len(df))

    df.to_csv("startup_data.csv", index=False)

    print("\nDataset Saved Successfully!")

    conn.close()

except mysql.connector.Error as error:
    print("\nDatabase Connection Error:", error)

except Exception as error:
    print("\nError:", error)
