# Test report

CPU pipeline: `sentence-transformers/all-MiniLM-L6-v2`, FAISS, `cross-encoder/ms-marco-MiniLM-L6-v2`, and `Qwen/Qwen2.5-1.5B-Instruct`.
Run `python evaluate.py` from the repository root to regenerate the results.

- Correct and grounded responses or refusals: **21/21**.
- Expected source retrieved in the top four for answerable questions: **13/13**.
- Correct refusals on unsupported questions: **8/8**.

A case passes when the returned text matches the expected answer or exact refusal and the source ID matches the expected source. For refusal cases the source must be absent.
This is a small acceptance test for the bundled dataset.

| Category | Question | Expected answer | Actual answer | Expected source | Actual source | Top four retrieved | Correctly grounded? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Factual | What are the library opening hours? | The library is open Monday through Saturday from 8:00 AM to 8:00 PM. | The library is open Monday through Saturday from 8:00 AM to 8:00 PM. | FAQ-01 | FAQ-01 | FAQ-01, FAQ-12, FAQ-08, FAQ-03 | Yes |
| Factual | Where is the admissions office located? | The admissions office is in Room A-104 of the Administration Block. | The admissions office is in Room A-104 of the Administration Block. | FAQ-05 | FAQ-05 | FAQ-05, FAQ-17, FAQ-04, FAQ-10 | Yes |
| Factual | What is the overdue fine for a library book? | The overdue library fine is ₹2 per book per day. | The overdue library fine is ₹2 per book per day. | FAQ-03 | FAQ-03 | FAQ-03, FAQ-01, FAQ-02, FAQ-10 | Yes |
| Factual | How can I reserve an indoor badminton court? | Reserve an indoor badminton court at the Sports Desk at least one day in advance. | Reserve an indoor badminton court at the Sports Desk at least one day in advance. | FAQ-19 | FAQ-19 | FAQ-19, FAQ-16, FAQ-09, FAQ-20 | Yes |
| Factual | Where can I download my exam hall ticket? | Download your exam hall ticket from the Examinations section of the student portal. | Download your exam hall ticket from the Examinations section of the student portal. | FAQ-20 | FAQ-20 | FAQ-20, FAQ-10, FAQ-09, FAQ-05 | Yes |
| Paraphrase | How long can I keep borrowed books as an undergrad? | Undergraduates can borrow up to four books for 14 days. | Undergraduates can borrow up to four books for 14 days. | FAQ-02 | FAQ-02 | FAQ-02, FAQ-03, FAQ-10, FAQ-01 | Yes |
| Paraphrase | I forgot my portal password. What should I do? | Select Forgot Password on the student portal and follow the reset link sent to your registered college email. | Select Forgot Password on the student portal and follow the reset link sent to your registered college email. | FAQ-07 | FAQ-07 | FAQ-07, FAQ-06, FAQ-09, FAQ-10 | Yes |
| Paraphrase | What time can I catch the shuttle at Central Station on a weekday? | On weekdays the campus shuttle leaves Central Station at 7:20 AM and 8:10 AM. | On weekdays the campus shuttle leaves Central Station at 7:20 AM and 8:10 AM. | FAQ-08 | FAQ-08 | FAQ-08, FAQ-01, FAQ-12, FAQ-19 | Yes |
| Paraphrase | Where do I pick up my campus identification card? | Collect your student ID card from the Student Services Desk in Room B-106. | Collect your student ID card from the Student Services Desk in Room B-106. | FAQ-10 | FAQ-10 | FAQ-10, FAQ-09, FAQ-16, FAQ-06 | Yes |
| Paraphrase | My hostel tap is broken. Where should I report it? | Report hostel maintenance issues through the Hostel Services section of the student portal. | Report hostel maintenance issues through the Hostel Services section of the student portal. | FAQ-14 | FAQ-14 | FAQ-14, FAQ-13, FAQ-03, FAQ-15 | Yes |
| Unsupported | What is the annual tuition fee? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | — | — | FAQ-09, FAQ-03, FAQ-05, FAQ-11 | Yes |
| Unsupported | Who won the 2018 FIFA World Cup? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | — | — | FAQ-15, FAQ-20, FAQ-11, FAQ-05 | Yes |
| Unsupported | Does the library lend laptops to students? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | — | — | FAQ-03, FAQ-02, FAQ-10, FAQ-16 | Yes |
| Unsupported | How much does a shuttle pass cost? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | — | — | FAQ-09, FAQ-08, FAQ-03, FAQ-20 | Yes |
| Unsupported | What is the Wi-Fi speed in the main computer lab? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | — | — | FAQ-15, FAQ-06, FAQ-16, FAQ-10 | Yes |
| Paraphrase | When is the latest I can get back into the hostel at night? | Hostel residents must return by 9:30 PM unless they have prior approval from the warden. | Hostel residents must return by 9:30 PM unless they have prior approval from the warden. | FAQ-13 | FAQ-13 | FAQ-13, FAQ-14, FAQ-01, FAQ-08 | Yes |
| Paraphrase | What time does the medical centre close on weekdays? | The campus health centre is open Monday through Friday from 9:00 AM to 5:00 PM. | The campus health centre is open Monday through Friday from 9:00 AM to 5:00 PM. | FAQ-12 | FAQ-12 | FAQ-12, FAQ-01, FAQ-08, FAQ-17 | Yes |
| Paraphrase | What do I need to bring to verify my undergraduate admission? | Bring your Class 10 and Class 12 marksheets and a government-issued photo ID for admission verification. | Bring your Class 10 and Class 12 marksheets and a government-issued photo ID for admission verification. | FAQ-04 | FAQ-04 | FAQ-04, FAQ-05, FAQ-09, FAQ-11 | Yes |
| Unsupported | What time does the placement office close? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | — | — | FAQ-17, FAQ-01, FAQ-12, FAQ-08 | Yes |
| Unsupported | Does collecting a student ID card cost money? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | — | — | FAQ-10, FAQ-09, FAQ-04, FAQ-16 | Yes |
| Unsupported | When does the campus shuttle run on Sunday? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | — | — | FAQ-08, FAQ-01, FAQ-12, FAQ-09 | Yes |
