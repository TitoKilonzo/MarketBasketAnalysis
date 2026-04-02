# Market Basket Analysis — src package
from .generate_data import generate_transactions
from .mba_engine    import (load_transactions, build_basket_matrix,
                             run_apriori, run_fpgrowth, generate_rules)
from .visualize     import generate_all_charts
from .insights      import BasketRecommender, generate_bundles, generate_insight_report
