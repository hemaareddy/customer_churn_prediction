# Extracted Business Rules

## Rule 1: High Churn Risk
IF:
    - Contract is 'Month-to-month'
    - InternetService is 'Fiber optic'
    - tenure > 13.50
    - PaymentMethod is 'Electronic check'
    - tenure <= 55.50
THEN: predicted class = **Churn**
- Samples at this leaf: **453**, Churn rate at this leaf: **75.2%**
- Business interpretation: This segment covers 453 training customers, of whom 75.2% churned.
- Suggested retention strategy: Offer a discounted 1- or 2-year contract upgrade to lock in loyalty. Enroll the customer in an early-tenure onboarding and check-in program. Encourage a switch to automatic bank transfer or credit card payment. Review fiber service quality/pricing complaints with the customer.

## Rule 2: High Churn Risk
IF:
    - Contract is 'Month-to-month'
    - InternetService is 'Fiber optic'
    - tenure <= 13.50
    - TotalCharges > 120.00
    - MonthlyCharges > 78.20
THEN: predicted class = **Churn**
- Samples at this leaf: **402**, Churn rate at this leaf: **87.8%**
- Business interpretation: This segment covers 402 training customers, of whom 87.8% churned.
- Suggested retention strategy: Offer a discounted 1- or 2-year contract upgrade to lock in loyalty. Enroll the customer in an early-tenure onboarding and check-in program. Review fiber service quality/pricing complaints with the customer. Offer a loyalty discount or a right-sized plan review.

## Rule 3: High Churn Risk
IF:
    - Contract is 'Month-to-month'
    - InternetService is NOT 'Fiber optic'
    - tenure <= 5.50
    - TechSupport is 'No'
THEN: predicted class = **Churn**
- Samples at this leaf: **300**, Churn rate at this leaf: **75.7%**
- Business interpretation: This segment covers 300 training customers, of whom 75.7% churned.
- Suggested retention strategy: Offer a discounted 1- or 2-year contract upgrade to lock in loyalty. Enroll the customer in an early-tenure onboarding and check-in program. Proactively offer a free trial of the Tech Support add-on.

## Rule 4: High Churn Risk
IF:
    - Contract is 'Month-to-month'
    - InternetService is NOT 'Fiber optic'
    - tenure > 5.50
    - PhoneService = No
THEN: predicted class = **Churn**
- Samples at this leaf: **195**, Churn rate at this leaf: **53.3%**
- Business interpretation: This segment covers 195 training customers, of whom 53.3% churned.
- Suggested retention strategy: Offer a discounted 1- or 2-year contract upgrade to lock in loyalty.

## Rule 5: High Churn Risk
IF:
    - Contract is 'Month-to-month'
    - InternetService is 'Fiber optic'
    - tenure <= 13.50
    - TotalCharges <= 120.00
THEN: predicted class = **Churn**
- Samples at this leaf: **193**, Churn rate at this leaf: **94.2%**
- Business interpretation: This segment covers 193 training customers, of whom 94.2% churned.
- Suggested retention strategy: Offer a discounted 1- or 2-year contract upgrade to lock in loyalty. Enroll the customer in an early-tenure onboarding and check-in program. Review fiber service quality/pricing complaints with the customer.
