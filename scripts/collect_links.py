"""
Central registry for mutual fund data sources and educational content.

This module stores curated URLs for AMFI, SEBI, and mutual fund FAQ resources.
"""

from typing import Dict


AMFI_URLS: Dict[str, str] = {
    "introduction_to_mutual_funds": "https://www.amfiindia.com/investor/knowledge-center-info?zoneName=IntroductionMutualFunds",
    "benefits_of_mutual_funds": "https://www.amfiindia.com/investor/knowledge-center-info?zoneName=BenefitsOfMutualFunds",
    "risk_in_mutual_funds": "https://www.amfiindia.com/investor/knowledge-center-info?zoneName=riskInMutualFunds",
    "types_of_mutual_funds": "https://www.amfiindia.com/investor/knowledge-center-info?zoneName=TypesOfMutualFunds",
    "sip": "https://www.amfiindia.com/investor/knowledge-center-info?zoneName=SIP",
    "nav": "https://www.amfiindia.com/investor/knowledge-center-info?zoneName=NAV",
    "expense_ratio": "https://www.amfiindia.com/investor/knowledge-center-info?zoneName=ExpenseRatio",
    "kyc": "https://www.amfiindia.com/investor/knowledge-center-info?zoneName=KYC",
    "elss": "https://www.amfiindia.com/investor/knowledge-center-info?zoneName=ELSS",
}

SEBI_URLS: Dict[str, str] = {
    "mutual_fund_regulations": "https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=30&ssid=14&smid=0",
    "investor_education": "https://www.sebi.gov.in/investor/investor-education.html",
    "circulars": "https://www.sebi.gov.in/legal/circulars.html",
}

MUTUAL_FUND_FAQ_URLS: Dict[str, str] = {
    "what_are_mutual_funds": "https://www.moneycontrol.com/news/business/personal-finance/mutual-funds-faqs-you-should-know-before-investing-4177481.html",
    "how_to_choose_funds": "https://economictimes.indiatimes.com/wealth/invest/how-to-choose-mutual-funds/articleshow/78204665.cms",
    "sip_faq": "https://www.nseindia.com/invest/investor-protection/mutual-funds/sip/faq",
}
