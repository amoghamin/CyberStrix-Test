"""
Wallet-to-Wallet Graph Builder
SIH PS 26146

Graph:
    Wallet A  --->  Wallet B

Only canonical wallets from wallets_reference.csv are included.

Excluded:
    - disposable addresses
    - IP addresses
    - transaction nodes
"""

from collections import defaultdict

import networkx as nx
import pandas as pd

from ingest import load_transactions


# =========================================================
# INPUT FILES
# =========================================================

TX_PATH = "output/transactions.csv"
WALLETS_PATH = "output/wallets_reference.csv"
ALERTS_PATH = "output/alerts.csv"


# =========================================================
# RISK LEVELS
# =========================================================

TIER_RANK = {
    "high": 3,
    "medium-high": 2,
    "worth reviewing": 1,
    "none": 0,
}

TIER_COLOR = {
    "high": "#e63946",
    "medium-high": "#f4a261",
    "worth reviewing": "#e9c46a",
    "none": "#a8b0b8",
}


# =========================================================
# ADDRESS -> CANONICAL WALLET
# =========================================================

def build_address_to_wallet(wallets_df):

    return dict(
        zip(
            wallets_df["address"],
            wallets_df["wallet_id"]
        )
    )


# =========================================================
# BUILD WALLET -> WALLET GRAPH
# =========================================================

def build_wallet_graph(
    tx_df,
    wallets_df,
    alerts_df
):

    addr_to_wallet = build_address_to_wallet(
        wallets_df
    )

    wallet_info = (
        wallets_df
        .set_index("wallet_id")
        .to_dict("index")
    )

    # -----------------------------------------------------
    # Alert information for each wallet
    # -----------------------------------------------------

    alert_rollup = defaultdict(
        lambda: {
            "n_alerts": 0,
            "max_tier": "none"
        }
    )

    for _, row in alerts_df.iterrows():

        wallet_id = row["canonical_wallet_id"]
        tier = row["priority_tier"]

        alert_rollup[wallet_id]["n_alerts"] += 1

        current_tier = alert_rollup[
            wallet_id
        ]["max_tier"]

        if TIER_RANK.get(tier, 0) > TIER_RANK.get(
            current_tier,
            0
        ):
            alert_rollup[
                wallet_id
            ]["max_tier"] = tier

    # -----------------------------------------------------
    # TXID -> alert tier
    # -----------------------------------------------------

    tx_tier = dict(
        zip(
            alerts_df["txid"],
            alerts_df["priority_tier"]
        )
    )

    # -----------------------------------------------------
    # Directed graph
    # -----------------------------------------------------

    G = nx.DiGraph()

    # -----------------------------------------------------
    # Add all canonical wallets
    # -----------------------------------------------------

    for wallet_id, info in wallet_info.items():

        alert_info = alert_rollup.get(
            wallet_id,
            {
                "n_alerts": 0,
                "max_tier": "none"
            }
        )

        G.add_node(
            wallet_id,

            node_type="wallet",

            wallet_id=wallet_id,

            address=info.get(
                "address",
                "?"
            ),

            country=info.get(
                "country",
                "?"
            ),

            asn=info.get(
                "asn",
                "?"
            ),

            script_type=info.get(
                "script_type",
                "?"
            ),

            typical_amount_btc=info.get(
                "typical_amount_btc",
                0.0
            ),

            n_alerts=alert_info[
                "n_alerts"
            ],

            max_priority_tier=alert_info[
                "max_tier"
            ],

            is_alerted=(
                alert_info["n_alerts"] > 0
            ),
        )

    # =====================================================
    # PROCESS TRANSACTIONS
    # =====================================================

    skipped_transactions = 0
    usable_transactions = 0

    for _, tx in tx_df.iterrows():

        input_addresses = tx[
            "input_addresses"
        ]

        output_addresses = tx[
            "output_addresses"
        ]

        output_amounts = tx[
            "output_amounts"
        ]

        # -------------------------------------------------
        # Resolve addresses -> canonical wallets
        # -------------------------------------------------

        input_wallets = [
            addr_to_wallet[address]
            for address in input_addresses
            if address in addr_to_wallet
        ]

        output_wallets = [
            addr_to_wallet[address]
            for address in output_addresses
            if address in addr_to_wallet
        ]

        # Remove duplicate wallet IDs
        input_wallets = list(
            dict.fromkeys(input_wallets)
        )

        output_wallets = list(
            dict.fromkeys(output_wallets)
        )

        # -------------------------------------------------
        # No wallet-to-wallet relationship
        # -------------------------------------------------

        if (
            not input_wallets
            or not output_wallets
        ):
            skipped_transactions += 1
            continue

        usable_transactions += 1

        # -------------------------------------------------
        # Total BTC in outputs
        # -------------------------------------------------

        total_btc = sum(
            output_amounts
        ) if output_amounts else 0.0

        # -------------------------------------------------
        # Number of wallet pairs
        # -------------------------------------------------

        n_pairs = (
            len(input_wallets)
            * len(output_wallets)
        )

        if n_pairs == 0:
            continue

        # -------------------------------------------------
        # Simplified BTC attribution
        #
        # If a transaction has multiple inputs/outputs,
        # the total output BTC is distributed evenly
        # across the wallet pairs.
        # -------------------------------------------------

        btc_per_pair = (
            total_btc / n_pairs
        )

        fee_per_pair = (
            float(tx["fee"]) / n_pairs
        )

        tier = tx_tier.get(
            tx["txid"],
            "none"
        )

        # =================================================
        # WALLET -> WALLET EDGES
        # =================================================

        for source_wallet in input_wallets:

            for destination_wallet in output_wallets:

                # Ignore self-transfers
                if (
                    source_wallet
                    == destination_wallet
                ):
                    continue

                # -------------------------------------------------
                # Existing relationship
                # -------------------------------------------------

                if G.has_edge(
                    source_wallet,
                    destination_wallet
                ):

                    edge = G[
                        source_wallet
                    ][
                        destination_wallet
                    ]

                    edge["n_tx"] += 1

                    edge["total_btc"] += (
                        btc_per_pair
                    )

                    edge["total_fee"] += (
                        fee_per_pair
                    )

                    edge["txids"].append(
                        tx["txid"]
                    )

                    # Keep highest priority
                    if TIER_RANK.get(
                        tier,
                        0
                    ) > TIER_RANK.get(
                        edge["max_priority_tier"],
                        0
                    ):

                        edge[
                            "max_priority_tier"
                        ] = tier

                # -------------------------------------------------
                # New relationship
                # -------------------------------------------------

                else:

                    G.add_edge(
                        source_wallet,
                        destination_wallet,

                        edge_type="money",

                        n_tx=1,

                        total_btc=btc_per_pair,

                        total_fee=fee_per_pair,

                        txids=[
                            tx["txid"]
                        ],

                        max_priority_tier=tier,
                    )

    return (
        G,
        usable_transactions,
        skipped_transactions
    )


# =========================================================
# GRAPHML EXPORT
# =========================================================

def export_graphml(
    G,
    output_path
):

    G_export = G.copy()

    # GraphML cannot store Python lists
    for _, _, data in G_export.edges(
        data=True
    ):

        data["txids"] = ",".join(
            str(txid)
            for txid in data["txids"]
        )

    nx.write_graphml(
        G_export,
        output_path
    )


# =========================================================
# INTERACTIVE PYVIS GRAPH
# =========================================================

def render_pyvis_html(
    G,
    output_path
):

    from pyvis.network import Network

    net = Network(
        height="900px",
        width="100%",

        directed=True,

        notebook=False,

        bgcolor="#111318",

        font_color="#e8e8e8",

        cdn_resources="in_line",
    )

    # -----------------------------------------------------
    # Physics
    # -----------------------------------------------------

    net.barnes_hut(
        gravity=-2500,
        central_gravity=0.15,
        spring_length=160,
        spring_strength=0.02,
    )

    # =====================================================
    # NODES
    # =====================================================

    for wallet_id, data in G.nodes(
        data=True
    ):

        tier = data.get(
            "max_priority_tier",
            "none"
        )

        color = TIER_COLOR.get(
            tier,
            TIER_COLOR["none"]
        )

        n_alerts = data.get(
            "n_alerts",
            0
        )

        # Alerted wallets become larger
        size = 16 + (
            5 * min(
                n_alerts,
                6
            )
        )

        label = f"Wallet #{wallet_id}"

        title = (
            f"<b>Wallet #{wallet_id}</b><br>"
            f"Address: {data.get('address', '?')}<br>"
            f"Country: {data.get('country', '?')}<br>"
            f"ASN: {data.get('asn', '?')}<br>"
            f"Script: {data.get('script_type', '?')}<br>"
            f"Alerts: {n_alerts}<br>"
            f"Risk: {tier}"
        )

        net.add_node(
            wallet_id,

            label=label,

            title=title,

            color=color,

            size=size,

            shape="dot",

            borderWidth=(
                4
                if data.get("is_alerted")
                else 1
            ),
        )

    # =====================================================
    # EDGES
    # =====================================================

    for source, destination, data in G.edges(
        data=True
    ):

        tier = data.get(
            "max_priority_tier",
            "none"
        )

        color = TIER_COLOR.get(
            tier,
            "#4a5058"
        )

        n_tx = data.get(
            "n_tx",
            1
        )

        total_btc = data.get(
            "total_btc",
            0.0
        )

        # More transactions = thicker edge
        width = 1 + min(
            n_tx,
            8
        )

        title = (
            f"<b>Wallet #{source} → "
            f"Wallet #{destination}</b><br>"
            f"Transactions: {n_tx}<br>"
            f"BTC moved: {total_btc:.4f}<br>"
            f"Priority: {tier}"
        )

        net.add_edge(
            source,
            destination,

            arrows="to",

            width=width,

            color=color,

            title=title,
        )

    # =====================================================
    # INTERACTION
    # =====================================================

    net.set_options("""
    {
        "physics": {
            "stabilization": {
                "iterations": 200
            }
        },
        "interaction": {
            "hover": true,
            "tooltipDelay": 100,
            "navigationButtons": true,
            "keyboard": true
        }
    }
    """)

    # -----------------------------------------------------
    # UTF-8 HTML
    # -----------------------------------------------------

    html = net.generate_html(
        notebook=False
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(html)


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "Loading transaction data..."
    )

    tx_df = load_transactions(
        TX_PATH
    )

    wallets_df = pd.read_csv(
        WALLETS_PATH
    )

    alerts_df = pd.read_csv(
        ALERTS_PATH
    )

    print(
        f"Transactions: {len(tx_df)}"
    )

    print(
        f"Canonical wallets: "
        f"{len(wallets_df)}"
    )

    print(
        f"Alerts: {len(alerts_df)}"
    )

    # =====================================================
    # BUILD GRAPH
    # =====================================================

    (
        G,
        usable_transactions,
        skipped_transactions
    ) = build_wallet_graph(
        tx_df,
        wallets_df,
        alerts_df
    )

    # =====================================================
    # STATISTICS
    # =====================================================

    alerted_wallets = sum(
        1
        for _, data
        in G.nodes(data=True)
        if data.get("is_alerted")
    )

    print(
        "\n=============================="
    )

    print(
        "WALLET-TO-WALLET GRAPH"
    )

    print(
        "=============================="
    )

    print(
        f"Wallet nodes: "
        f"{G.number_of_nodes()}"
    )

    print(
        f"Wallet-to-wallet connections: "
        f"{G.number_of_edges()}"
    )

    print(
        f"Alerted wallets: "
        f"{alerted_wallets}"
    )

    print(
        f"Transactions used: "
        f"{usable_transactions}"
    )

    print(
        f"Transactions skipped: "
        f"{skipped_transactions}"
    )

    # =====================================================
    # OUTPUT FILES
    # =====================================================

    graphml_path = (
        "output/"
        "entity_graph_wallet_wallet.graphml"
    )

    html_path = (
        "output/"
        "entity_graph_wallet_wallet.html"
    )

    # =====================================================
    # SAVE GRAPHML
    # =====================================================

    export_graphml(
        G,
        graphml_path
    )

    print(
        f"\nWrote: {graphml_path}"
    )

    # =====================================================
    # SAVE INTERACTIVE HTML
    # =====================================================

    render_pyvis_html(
        G,
        html_path
    )

    print(
        f"Wrote: {html_path}"
    )

    print(
        "\nWallet-to-wallet graph "
        "generation complete."
    )


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()