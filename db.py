import mysql.connector

def get_db():
    return mysql.connector.connect(
        host="srv441.hstgr.io", 
        user="u137138991_truckscan",
        password="@AnprB1_",
        database="u137138991_truckscan",
        port=3306
    )
