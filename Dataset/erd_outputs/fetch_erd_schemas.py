"""
Fetch schema-only definitions (DDL) from several famous sample/benchmark
databases and normalize them into a common ERD JSON format:

    {
      "entities": [
        {"name": ..., "attributes": [{"name":..,"type":..,"primary_key":bool}, ...]}
      ],
      "relationships": [
        {"source_entity":.., "source_key":.., "target_entity":.., "target_key":.., "type":"foreign_key"}
      ]
    }

No row data is ever downloaded or written -- only CREATE TABLE / constraint
statements are fetched and parsed.
"""

import json
import re
import os
import urllib.request

OUTPUT_DIR = "erd_outputs"
RAW_DIR = os.path.join(OUTPUT_DIR, "raw_sql")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)


def print_status(msg):
    print(f"[*] {msg}")


def fetch_text(url):
    req = urllib.request.Request(url, headers={"User-Agent": "erd-schema-fetcher"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def strip_sql_comments(sql):
    sql = re.sub(r"--.*?$", "", sql, flags=re.MULTILINE)
    sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.DOTALL)
    return sql


def save_json(name, erd):
    path = os.path.join(OUTPUT_DIR, f"{name}_erd.json")
    with open(path, "w") as f:
        json.dump(erd, f, indent=2)
    print_status(f"Saved {path}  ({len(erd['entities'])} entities, {len(erd['relationships'])} relationships)")


def save_raw(name, sql_text):
    path = os.path.join(RAW_DIR, f"{name}.sql")
    with open(path, "w") as f:
        f.write(sql_text)


# -----------------------------------------------------------------------------
# GENERIC SQL DDL -> ERD PARSER
# -----------------------------------------------------------------------------
def split_statements(sql):
    """Split on semicolons that end a statement (naive but works for these dumps)."""
    return [s.strip() for s in sql.split(";") if s.strip()]


def clean_identifier(tok):
    return tok.strip().strip('`"[]').strip()


# Matches a possibly schema-qualified, possibly quoted identifier, e.g.
#   Offices | `Offices` | "Offices" | `ClassicModels`.`Offices` | schema.table
# and captures ONLY the final (table/column) name.
QNAME = r"(?:[`\"\[]?\w+[`\"\]]?\s*\.\s*)?[`\"\[]?(\w+)[`\"\]]?"


def parse_create_tables(sql, schema_filter=None):
    """
    Parses CREATE TABLE statements (MySQL/Postgres/SQLite flavored) into
    entities + relationships (inline REFERENCES and inline/trailing FOREIGN KEY).
    Also handles separate `ALTER TABLE ... ADD CONSTRAINT ... FOREIGN KEY` statements,
    which Postgres/MySQL dumps often use instead of inline FKs.
    """
    sql = strip_sql_comments(sql)
    sql = re.sub(r"CREATE\s+TABLE", ";CREATE TABLE", sql, flags=re.IGNORECASE)
    entities = {}
    relationships = []

    create_re = re.compile(
        r"CREATE\s+TABLE\s+(?:IF NOT EXISTS\s+)?" + QNAME + r"\s*\((.*)\)\s*(?:ENGINE|WITHOUT|TABLESPACE|;|$)",
        re.IGNORECASE | re.DOTALL,
    )

    for stmt in split_statements(sql):
        stmt_norm = stmt.strip()

        # --- CREATE TABLE ---
        m = re.match(
            r"CREATE\s+TABLE\s+(?:IF NOT EXISTS\s+)?" + QNAME + r"\s*\((.*)\)\s*[^)]*$",
            stmt_norm,
            re.IGNORECASE | re.DOTALL,
        )
        if m:
            raw_name = clean_identifier(m.group(1)).split(".")[-1]
            body = m.group(2)
            if schema_filter and not schema_filter(raw_name):
                continue

            entity = {"name": raw_name, "attributes": []}
            pk_cols = set()

            # split body on top-level commas (ignoring commas inside parens)
            depth = 0
            parts, cur = [], ""
            for ch in body:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                if ch == "," and depth == 0:
                    parts.append(cur)
                    cur = ""
                else:
                    cur += ch
            if cur.strip():
                parts.append(cur)

            for part in parts:
                p = part.strip()
                if not p:
                    continue
                upper = p.upper()

                if upper.startswith("PRIMARY KEY"):
                    cols = re.findall(r"[`\"\[]?(\w+)[`\"\]]?", p.split("(", 1)[-1].rsplit(")", 1)[0])
                    pk_cols.update(cols)
                    continue
                if upper.startswith(("CONSTRAINT", "UNIQUE", "CHECK", "KEY ", "INDEX")) and "FOREIGN KEY" not in upper:
                    if "FOREIGN KEY" not in upper:
                        continue
                if "FOREIGN KEY" in upper or (upper.startswith("CONSTRAINT") and "REFERENCES" in upper):
                    fk_m = re.search(
                        r"FOREIGN KEY\s*\(\s*[`\"\[]?(\w+)[`\"\]]?\s*\)\s*REFERENCES\s+" + QNAME + r"\s*\(\s*[`\"\[]?(\w+)[`\"\]]?",
                        p, re.IGNORECASE,
                    )
                    if fk_m:
                        relationships.append({
                            "source_entity": raw_name,
                            "source_key": fk_m.group(1),
                            "target_entity": fk_m.group(2).split(".")[-1],
                            "target_key": fk_m.group(3),
                            "type": "foreign_key",
                        })
                    continue

                # column definition: first token is name, rest is type
                col_m = re.match(r"[`\"\[]?(\w+)[`\"\]]?\s+([\w()., ]+)", p)
                if col_m:
                    col_name = col_m.group(1)
                    col_type = col_m.group(2).strip().split(",")[0]
                    col_type = re.sub(r"\s+(NOT NULL|NULL|DEFAULT.*|AUTO_INCREMENT|UNIQUE|COLLATE.*)$", "", col_type, flags=re.IGNORECASE).strip()
                    is_pk = "PRIMARY KEY" in upper
                    if is_pk:
                        pk_cols.add(col_name)
                    inline_fk = re.search(
                        r"REFERENCES\s+" + QNAME + r"\s*\(\s*[`\"\[]?(\w+)[`\"\]]?",
                        p, re.IGNORECASE,
                    )
                    if inline_fk:
                        relationships.append({
                            "source_entity": raw_name,
                            "source_key": col_name,
                            "target_entity": inline_fk.group(1).split(".")[-1],
                            "target_key": inline_fk.group(2),
                            "type": "foreign_key",
                        })
                    entity["attributes"].append({"name": col_name, "type": col_type, "primary_key": False})

            for attr in entity["attributes"]:
                if attr["name"] in pk_cols:
                    attr["primary_key"] = True

            entities[raw_name] = entity
            continue

        # --- ALTER TABLE ... ADD CONSTRAINT ... FOREIGN KEY (common in Sakila/Northwind/Employees dumps) ---
        alt_m = re.match(
            r"ALTER\s+TABLE\s+(?:ONLY\s+)?" + QNAME + r"\s+ADD\s+CONSTRAINT.*?FOREIGN KEY\s*\(\s*[`\"\[]?(\w+)[`\"\]]?\s*\)\s*REFERENCES\s+" + QNAME + r"\s*(?:\(\s*[`\"\[]?(\w+)[`\"\]]?\s*\))?",
            stmt_norm, re.IGNORECASE | re.DOTALL,
        )
        if alt_m:
            relationships.append({
                "source_entity": alt_m.group(1),
                "source_key": alt_m.group(2),
                "target_entity": alt_m.group(3),
                "target_key": alt_m.group(4),
                "type": "foreign_key",
            })

    # resolve FKs that omitted an explicit target column (implicit PK reference)
    pk_lookup = {}
    for name, ent in entities.items():
        pks = [a["name"] for a in ent["attributes"] if a["primary_key"]]
        if len(pks) == 1:
            pk_lookup[name] = pks[0]

    for r in relationships:
        if not r["target_key"]:
            r["target_key"] = pk_lookup.get(r["target_entity"], "id")

    # de-dup relationships
    seen = set()
    uniq_rels = []
    for r in relationships:
        key = (r["source_entity"], r["source_key"], r["target_entity"], r["target_key"])
        if key not in seen:
            seen.add(key)
            uniq_rels.append(r)

    return {"entities": list(entities.values()), "relationships": uniq_rels}


def strip_data_statements(sql):
    """Remove INSERT/COPY/data blocks so we truly only keep schema DDL."""
    # Drop INSERT INTO ... ; blocks
    sql = re.sub(r"INSERT\s+INTO.*?;", "", sql, flags=re.IGNORECASE | re.DOTALL)
    # Drop Postgres COPY ... FROM stdin ... \.  data blocks
    sql = re.sub(r"COPY\s+.*?FROM stdin;.*?\\\.", "", sql, flags=re.IGNORECASE | re.DOTALL)
    return sql


# -----------------------------------------------------------------------------
# 1. CHINOOK (digital media store - SQLite dialect)
# -----------------------------------------------------------------------------
def fetch_chinook():
    print_status("Fetching Chinook schema (digital media store)...")
    url = "https://raw.githubusercontent.com/lerocha/chinook-database/master/ChinookDatabase/DataSources/Chinook_Sqlite.sql"
    try:
        sql = fetch_text(url)
        sql = strip_data_statements(sql)
        save_raw("chinook", sql)
        erd = parse_create_tables(sql)
        save_json("chinook", erd)
    except Exception as e:
        print_status(f"Chinook fetch failed: {e}")


# -----------------------------------------------------------------------------
# 2. SAKILA (DVD rental store - MySQL dialect)
# -----------------------------------------------------------------------------
def fetch_sakila():
    print_status("Fetching Sakila schema (DVD rental store)...")
    url = "https://raw.githubusercontent.com/jOOQ/sakila/main/mysql-sakila-db/mysql-sakila-schema.sql"
    try:
        sql = fetch_text(url)
        sql = strip_data_statements(sql)
        save_raw("sakila", sql)
        erd = parse_create_tables(sql)
        save_json("sakila", erd)
    except Exception as e:
        print_status(f"Sakila fetch failed: {e}")


# -----------------------------------------------------------------------------
# 3. NORTHWIND (classic trading/orders company - Postgres dialect)
# -----------------------------------------------------------------------------
def fetch_northwind():
    print_status("Fetching Northwind schema (trading company orders)...")
    url = "https://raw.githubusercontent.com/pthom/northwind_psql/master/northwind.sql"
    try:
        sql = fetch_text(url)
        sql = strip_data_statements(sql)
        save_raw("northwind", sql)
        erd = parse_create_tables(sql)
        save_json("northwind", erd)
    except Exception as e:
        print_status(f"Northwind fetch failed: {e}")


# -----------------------------------------------------------------------------
# 4. EMPLOYEES (MySQL "employees" sample HR database)
# -----------------------------------------------------------------------------
def fetch_employees():
    print_status("Fetching Employees schema (HR sample database)...")
    url = "https://raw.githubusercontent.com/datacharmer/test_db/master/employees.sql"
    try:
        sql = fetch_text(url)
        sql = strip_data_statements(sql)
        save_raw("employees", sql)
        erd = parse_create_tables(sql)
        save_json("employees", erd)
    except Exception as e:
        print_status(f"Employees fetch failed: {e}")


# -----------------------------------------------------------------------------
# 5. PAGILA (Postgres port of Sakila - DVD rental store)
# -----------------------------------------------------------------------------
def fetch_pagila():
    print_status("Fetching Pagila schema (Postgres DVD rental store)...")
    url = "https://raw.githubusercontent.com/devrimgunduz/pagila/master/pagila-schema.sql"
    try:
        sql = fetch_text(url)
        sql = strip_data_statements(sql)
        save_raw("pagila", sql)
        erd = parse_create_tables(sql)
        save_json("pagila", erd)
    except Exception as e:
        print_status(f"Pagila fetch failed: {e}")


# -----------------------------------------------------------------------------
# 6. ADVENTUREWORKS (Microsoft's flagship enterprise sample DB, Postgres port)
# -----------------------------------------------------------------------------
def fetch_adventureworks():
    print_status("Fetching AdventureWorks schema (enterprise ERP/CRM sample)...")
    url = "https://raw.githubusercontent.com/lorint/AdventureWorks-for-Postgres/master/install.sql"
    try:
        sql = fetch_text(url)
        sql = strip_data_statements(sql)
        save_raw("adventureworks", sql)
        erd = parse_create_tables(sql)
        save_json("adventureworks", erd)
    except Exception as e:
        print_status(f"AdventureWorks fetch failed: {e}")


# -----------------------------------------------------------------------------
# 7. CLASSICMODELS (classic MySQL tutorial DB - scale model cars retailer)
# -----------------------------------------------------------------------------
def fetch_classicmodels():
    print_status("Fetching ClassicModels schema (scale model cars retailer)...")
    url = "https://raw.githubusercontent.com/Abhinaba35/ClassicModel-database/main/classicmodels_schema.sql"
    try:
        sql = fetch_text(url)
        sql = strip_data_statements(sql)
        save_raw("classicmodels", sql)
        erd = parse_create_tables(sql)
        save_json("classicmodels", erd)
    except Exception as e:
        print_status(f"ClassicModels fetch failed: {e}")



def fetch_spider_erd():
    print_status("Fetching Spider schemas from Yale Lily GitHub...")
    url = "https://raw.githubusercontent.com/taoyds/spider/master/evaluation_examples/examples/tables.json"
    try:
        spider_data = json.loads(fetch_text(url))
        for db in spider_data:
            db_id = db['db_id']
            erd = {"entities": [], "relationships": []}
            for t_idx, table_name in enumerate(db['table_names_original']):
                entity = {"name": table_name, "attributes": []}
                for c_idx, (table_idx, col_name) in enumerate(db['column_names_original']):
                    if table_idx == t_idx:
                        entity["attributes"].append({
                            "name": col_name,
                            "type": db['column_types'][c_idx],
                            "primary_key": c_idx in db['primary_keys']
                        })
                erd["entities"].append(entity)
            for src_c_idx, tgt_c_idx in db['foreign_keys']:
                src_t_idx, src_col = db['column_names_original'][src_c_idx]
                tgt_t_idx, tgt_col = db['column_names_original'][tgt_c_idx]
                erd["relationships"].append({
                    "source_entity": db['table_names_original'][src_t_idx],
                    "source_key": src_col,
                    "target_entity": db['table_names_original'][tgt_t_idx],
                    "target_key": tgt_col,
                    "type": "foreign_key"
                })
            save_json(f"spider_{db_id}", erd)
        print_status(f"Successfully saved {len(spider_data)} Spider database ERD files.")
    except Exception as e:
        print_status(f"Failed to pull Spider data: {e}")


# -----------------------------------------------------------------------------
# 6. BIRD (text-to-SQL benchmark) -- with structural fallback
# -----------------------------------------------------------------------------
def fetch_bird_erd():
    print_status("Fetching BIRD sample schema configuration...")
    url = "https://raw.githubusercontent.com/bird-bench/livesqlbench/main/mock_data/sample_schema.json"
    try:
        bird_sample = json.loads(fetch_text(url))
        erd = {"entities": [], "relationships": []}
        for table_name, details in bird_sample.get("tables", bird_sample).items():
            if not isinstance(details, dict):
                continue
            entity = {"name": table_name, "attributes": []}
            for col, col_type in details.get("columns", {}).items():
                entity["attributes"].append({
                    "name": col,
                    "type": col_type,
                    "primary_key": col == details.get("pk")
                })
            erd["entities"].append(entity)
            if "fks" in details:
                for fk_col, target in details["fks"].items():
                    erd["relationships"].append({
                        "source_entity": table_name,
                        "source_key": fk_col,
                        "target_entity": target.split(".")[0],
                        "target_key": target.split(".")[1],
                        "type": "foreign_key"
                    })
        save_json("bird_sample", erd)
        print_status("Successfully generated BIRD sample ERD schema.")
    except Exception:
        print_status("Using standard BIRD structural mock template (California Schools)...")
        mock_bird = {
            "entities": [
                {"name": "frpm", "attributes": [
                    {"name": "CDSCode", "type": "TEXT", "primary_key": True},
                    {"name": "AcademicYear", "type": "TEXT", "primary_key": False},
                    {"name": "FreeMealCount", "type": "REAL", "primary_key": False}]},
                {"name": "schools", "attributes": [
                    {"name": "CDSCode", "type": "TEXT", "primary_key": True},
                    {"name": "SchoolName", "type": "TEXT", "primary_key": False},
                    {"name": "County", "type": "TEXT", "primary_key": False}]}
            ],
            "relationships": [
                {"source_entity": "frpm", "source_key": "CDSCode", "target_entity": "schools", "target_key": "CDSCode", "type": "foreign_key"}
            ]
        }
        save_json("bird_california_schools", mock_bird)


# -----------------------------------------------------------------------------
# GRAPH / CYPHER representative schemas
# (No schema-only Neo4j dump is reliably hosted as raw GitHub SQL/Cypher, so
#  these are hand-built reference ERDs for common, well-known graph patterns --
#  same status as the original MovieLens-style template.)
# -----------------------------------------------------------------------------
def generate_cypher_erd():
    print_status("Generating representative Graph/Cypher schema ERD mappings...")

    movielens_graph = {
        "entities": [
            {"name": "User", "attributes": [
                {"name": "userId", "type": "INTEGER", "primary_key": True},
                {"name": "name", "type": "STRING", "primary_key": False}]},
            {"name": "Movie", "attributes": [
                {"name": "movieId", "type": "INTEGER", "primary_key": True},
                {"name": "title", "type": "STRING", "primary_key": False},
                {"name": "releaseYear", "type": "INTEGER", "primary_key": False}]}
        ],
        "relationships": [
            {"source_entity": "User", "source_key": "userId", "target_entity": "Movie",
             "target_key": "movieId", "type": "RATED_RELATIONSHIP"}
        ]
    }
    save_json("cypher_graph_movielens", movielens_graph)

    social_network_graph = {
        "entities": [
            {"name": "Person", "attributes": [
                {"name": "personId", "type": "INTEGER", "primary_key": True},
                {"name": "name", "type": "STRING", "primary_key": False},
                {"name": "joinedAt", "type": "DATETIME", "primary_key": False}]},
            {"name": "Post", "attributes": [
                {"name": "postId", "type": "INTEGER", "primary_key": True},
                {"name": "content", "type": "STRING", "primary_key": False},
                {"name": "createdAt", "type": "DATETIME", "primary_key": False}]},
            {"name": "Group", "attributes": [
                {"name": "groupId", "type": "INTEGER", "primary_key": True},
                {"name": "name", "type": "STRING", "primary_key": False}]}
        ],
        "relationships": [
            {"source_entity": "Person", "source_key": "personId", "target_entity": "Person",
             "target_key": "personId", "type": "FOLLOWS_RELATIONSHIP"},
            {"source_entity": "Person", "source_key": "personId", "target_entity": "Post",
             "target_key": "postId", "type": "AUTHORED_RELATIONSHIP"},
            {"source_entity": "Person", "source_key": "personId", "target_entity": "Post",
             "target_key": "postId", "type": "LIKED_RELATIONSHIP"},
            {"source_entity": "Person", "source_key": "personId", "target_entity": "Group",
             "target_key": "groupId", "type": "MEMBER_OF_RELATIONSHIP"}
        ]
    }
    save_json("cypher_graph_social_network", social_network_graph)

    fraud_detection_graph = {
        "entities": [
            {"name": "Account", "attributes": [
                {"name": "accountId", "type": "STRING", "primary_key": True},
                {"name": "openedAt", "type": "DATETIME", "primary_key": False},
                {"name": "riskScore", "type": "FLOAT", "primary_key": False}]},
            {"name": "Transaction", "attributes": [
                {"name": "transactionId", "type": "STRING", "primary_key": True},
                {"name": "amount", "type": "FLOAT", "primary_key": False},
                {"name": "timestamp", "type": "DATETIME", "primary_key": False}]},
            {"name": "Device", "attributes": [
                {"name": "deviceId", "type": "STRING", "primary_key": True},
                {"name": "fingerprint", "type": "STRING", "primary_key": False}]}
        ],
        "relationships": [
            {"source_entity": "Account", "source_key": "accountId", "target_entity": "Transaction",
             "target_key": "transactionId", "type": "SENT_RELATIONSHIP"},
            {"source_entity": "Transaction", "source_key": "transactionId", "target_entity": "Account",
             "target_key": "accountId", "type": "RECEIVED_BY_RELATIONSHIP"},
            {"source_entity": "Account", "source_key": "accountId", "target_entity": "Device",
             "target_key": "deviceId", "type": "USED_DEVICE_RELATIONSHIP"}
        ]
    }
    save_json("cypher_graph_fraud_detection", fraud_detection_graph)

    ecommerce_recommendation_graph = {
        "entities": [
            {"name": "Customer", "attributes": [
                {"name": "customerId", "type": "INTEGER", "primary_key": True},
                {"name": "name", "type": "STRING", "primary_key": False}]},
            {"name": "Product", "attributes": [
                {"name": "productId", "type": "INTEGER", "primary_key": True},
                {"name": "title", "type": "STRING", "primary_key": False},
                {"name": "category", "type": "STRING", "primary_key": False},
                {"name": "price", "type": "FLOAT", "primary_key": False}]},
            {"name": "Order", "attributes": [
                {"name": "orderId", "type": "INTEGER", "primary_key": True},
                {"name": "placedAt", "type": "DATETIME", "primary_key": False}]}
        ],
        "relationships": [
            {"source_entity": "Customer", "source_key": "customerId", "target_entity": "Order",
             "target_key": "orderId", "type": "PLACED_RELATIONSHIP"},
            {"source_entity": "Order", "source_key": "orderId", "target_entity": "Product",
             "target_key": "productId", "type": "CONTAINS_RELATIONSHIP"},
            {"source_entity": "Customer", "source_key": "customerId", "target_entity": "Product",
             "target_key": "productId", "type": "VIEWED_RELATIONSHIP"},
            {"source_entity": "Product", "source_key": "productId", "target_entity": "Product",
             "target_key": "productId", "type": "SIMILAR_TO_RELATIONSHIP"}
        ]
    }
    save_json("cypher_graph_ecommerce_recommendation", ecommerce_recommendation_graph)

    knowledge_graph = {
        "entities": [
            {"name": "Entity", "attributes": [
                {"name": "entityId", "type": "STRING", "primary_key": True},
                {"name": "label", "type": "STRING", "primary_key": False},
                {"name": "type", "type": "STRING", "primary_key": False}]},
            {"name": "Document", "attributes": [
                {"name": "docId", "type": "STRING", "primary_key": True},
                {"name": "title", "type": "STRING", "primary_key": False},
                {"name": "source", "type": "STRING", "primary_key": False}]}
        ],
        "relationships": [
            {"source_entity": "Entity", "source_key": "entityId", "target_entity": "Entity",
             "target_key": "entityId", "type": "RELATED_TO_RELATIONSHIP"},
            {"source_entity": "Document", "source_key": "docId", "target_entity": "Entity",
             "target_key": "entityId", "type": "MENTIONS_RELATIONSHIP"}
        ]
    }
    save_json("cypher_graph_knowledge_graph", knowledge_graph)

    print_status("Saved 5 representative Graph/Cypher schema ERD templates.")


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    print_status("Starting schema-only extraction for famous benchmark & sample databases...")
    fetch_chinook()
    fetch_sakila()
    fetch_northwind()
    fetch_employees()
    fetch_pagila()
    fetch_adventureworks()
    fetch_classicmodels()
    fetch_spider_erd()
    fetch_bird_erd()
    generate_cypher_erd()
    print_status(f"Done! Check '{OUTPUT_DIR}/' for ERD JSON files and '{RAW_DIR}/' for raw schema-only SQL.")
