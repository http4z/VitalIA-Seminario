# src/db/selector_dal.py
from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()

def get_dal():
    """
    Selecciona el DAL en base a .env (VITALIA_DAL=sqlite|mysql).
    Fallback seguro a SQLite si falta MySQL o su adaptador.
    """
    flavor = (os.getenv("VITALIA_DAL", "sqlite") or "sqlite").strip().lower()

    if flavor == "mysql":
        try:
            from .mysql_adaptador import MySQLDAL  
            return MySQLDAL()
        except Exception:
            pass

    # Default / fallback
    from .sqlite_adaptador import SQLiteDAL
    return SQLiteDAL()
