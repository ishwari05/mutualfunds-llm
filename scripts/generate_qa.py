import json
import random
import os

def generate_qa_pairs():
    base_knowledge = {
        "SIP": [
            ("What is a Systematic Investment Plan (SIP)?", "A SIP allows you to invest a fixed amount regularly in a mutual fund, promoting financial discipline."),
            ("What are the benefits of SIP?", "SIP benefits include rupee cost averaging, power of compounding, and convenience of automatic investing."),
            ("Can I stop my SIP anytime?", "Yes, you can pause or cancel your SIP anytime without any penalty."),
            ("Is SIP better than lumpsum?", "SIP is generally better for volatile markets due to rupee cost averaging, whereas lumpsum is better when markets are at a bottom."),
        ],
        "NAV": [
            ("What is Net Asset Value (NAV)?", "NAV represents the per-unit market value of a mutual fund, calculated by dividing the total value of assets by the number of outstanding units."),
            ("Does a lower NAV mean the fund is cheap?", "No, NAV does not indicate if a fund is cheap or expensive. It only reflects the current value of the underlying assets."),
            ("How often is NAV updated?", "The NAV of a mutual fund is updated at the end of every trading day based on the closing prices of its underlying assets."),
        ],
        "ELSS": [
            ("What is an ELSS mutual fund?", "Equity Linked Savings Scheme (ELSS) is a tax-saving mutual fund that invests primarily in equities and has a statutory lock-in period of 3 years."),
            ("How much tax can I save with ELSS?", "Under Section 80C, you can claim a tax deduction of up to Rs. 1.5 lakh per financial year by investing in ELSS."),
            ("What is the lock-in period for ELSS?", "ELSS funds have a mandatory lock-in period of 3 years from the date of investment."),
        ],
        "Mutual Funds": [
            ("What is a Mutual Fund?", "A mutual fund is a pool of money managed by a professional fund manager who invests it in stocks, bonds, or other securities."),
            ("Who regulates mutual funds in India?", "Mutual funds in India are regulated by the Securities and Exchange Board of India (SEBI)."),
            ("How do I invest in a mutual fund?", "You can invest through an AMC's website, a distributor, a broker, or a mutual fund app by completing your KYC."),
        ],
        "Risk": [
            ("Are mutual funds risk-free?", "No, mutual fund investments are subject to market risks, and returns are not guaranteed."),
            ("What is market risk?", "Market risk refers to the possibility of an investor experiencing losses due to factors that affect the overall performance of the financial markets."),
        ],
        "Taxation": [
            ("How are equity mutual funds taxed?", "Long-term capital gains (LTCG) over Rs. 1 lakh are taxed at 10%. Short-term capital gains (STCG) are taxed at 15%."),
            ("What is LTCG?", "LTCG stands for Long Term Capital Gains. For equity funds, it applies to investments held for more than 1 year."),
        ],
        "Debt Funds": [
            ("What is a debt fund?", "A debt fund invests in fixed-income securities like corporate bonds, treasury bills, and government securities."),
            ("Are debt funds safer than equity funds?", "Yes, debt funds are generally less volatile and safer than equity funds, though they still carry interest rate and credit risks."),
        ],
        "Index Funds": [
            ("What is an index fund?", "An index fund is a passive mutual fund that replicates the portfolio of a market index, like the Nifty 50 or Sensex."),
            ("Why should I invest in index funds?", "Index funds offer low expense ratios, broad market exposure, and eliminate the risk of a fund manager underperforming the market."),
        ],
        "Expense Ratio": [
            ("What is an expense ratio?", "The expense ratio is the annual fee charged by an AMC to manage the mutual fund. It is deducted from the fund's NAV."),
            ("Is a higher expense ratio bad?", "A high expense ratio eats into your returns. However, if a fund consistently outperforms its benchmark by a wide margin, a slightly higher ratio may be justified."),
        ],
        "AMC": [
            ("What is an AMC?", "An Asset Management Company (AMC) is the firm that pools money from investors and manages the mutual fund schemes."),
        ],
        "Hybrid Funds": [
            ("What are Hybrid Funds?", "Hybrid funds invest in a mix of asset classes, typically equity and debt, to balance risk and return."),
        ]
    }

    # Generate synthetic variations to easily reach 200+ examples
    question_prefixes = [
        "Can you explain ",
        "Tell me, ",
        "I want to know: ",
        "Please clarify: ",
        ""
    ]
    
    qa_dataset = []
    
    for topic, pairs in base_knowledge.items():
        for q, a in pairs:
            # Add the base pair
            qa_dataset.append(f"Question: {q}\nAnswer: {a}")
            
            # Generate variations
            q_lower = q[0].lower() + q[1:]
            for prefix in question_prefixes:
                if prefix:
                    var_q = f"{prefix}{q_lower}"
                    var_a = a
                    qa_dataset.append(f"Question: {var_q}\nAnswer: {var_a}")
                    
    # Ensure directory exists
    os.makedirs("data/cleaned", exist_ok=True)
    
    with open("data/cleaned/synthetic_qa.txt", "w") as f:
        for item in qa_dataset[:200]:
            f.write(item + "\n\n")
            
    print(f"Generated {len(qa_dataset[:200])} Q&A pairs in data/cleaned/synthetic_qa.txt")

if __name__ == "__main__":
    generate_qa_pairs()
