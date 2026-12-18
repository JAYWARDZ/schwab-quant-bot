# Lifetime Institutional Charter (`schwab-quant-bot`)

**Adopted:** 2026-12-17  
**Status:** Permanent Project Charter (Long-Run Wealth, Status & Alternative Venues Trajectory)

> **Mission Gate Alignment:** Strictly regulated traditional financial markets (US equities, ETFs, options, CME futures, Treasuries/fixed income, regulated private secondary equity, and regulated credit). Zero crypto, sports betting, or unregulated schemes. Every step serves one goal: **compounding profitable returns into institutional status, lower execution friction, and Direct Market Access (DMA)** — with `schwab-quant-bot` supporting that trajectory rather than limiting it.

---

## Plain-English Summary (ELI5)

Even if your trading operation is as sharp as a Wall Street hedge fund, retail brokers still treat an individual trader like a tourist: higher fees, slower routing, zero access to private pre-IPO shares, and no seat at institutional tables.

**Institutions get VIP treatment for three simple reasons:**
1. **Legal badges** — company structure + SEC/CFTC status levels that legally let counterparties deal with you.
2. **Volume & collateral** — enough money or trade flow that brokers, exchanges, and clearing firms want your business.
3. **Proof** — clean, verifiable live brokerage records showing your strategy (whether discretionary, systematic, or bot-supported) safely makes money.

You do **not** need `$10M` to start. Today — even under `$15k` — you can log institutional-grade slippage/trade records from Trade #1 (`TcaStore`), optionally prep for the `$187` Series 65 exam, and stay 95% focused on compounding live returns up the ladder (`$25k` → `$100k` → `$500k` → `$5M+`) without wasting money on premature legal fees.

---

## 1. The Legal & Regulatory Status Ladder

### A. Business & Tax Structure (Solo Trader → Proprietary Trading Firm)
- **Trader Tax Status (TTS):** IRS facts-and-circumstances status (continuous, high-frequency trading) allowing business expense deductions for data, servers, and software.
- **IRC Section 475(f) (Mark-to-Market):** Eliminates wash-sale rules and the `$3,000` capital-loss cap. Hard deadline: April 15 (individual/C-Corp) or March 15 (S-Corp/partnership), or **75 days from formation** for a brand-new entity.
- **Quantitative TTS / IRC §475(f) Trade-Count Gate Warning:** IRS Tax Court precedent (*Poppe*, *Endicott*, *Assaderaghi*, *Holsinger*) requires substantial, regular, continuous short-term trading — typically **~720+ annualized trades** across **~75%+ of trading days** with short average holding periods (`<= ~31 days`). **Swing-only ETF rotation and monthly Cash-Secured Wheel strategies alone rarely satisfy IRS TTS volume** without verified active intraday turnover (e.g., Track C CME Micro Futures or intraday equities). Never file a §475(f) mark-to-market election without a written TTS eligibility review from a specialist trading CPA.
- **Entity Choice:** **Trading LLC** (cleanest for institutional onboarding + LEI issuance); optional **Management S-Corp** overlay for W-2 / Solo 401(k) deductions once profits justify CPA overhead. Avoid naive C-Corps (NOL traps / PHC tax).

### B. SEC & CFTC Qualification Thresholds (Verified Current 2026 Numbers)
| Status | Exact Threshold | What It Unlocks |
| :--- | :--- | :--- |
| **Accredited Investor** *(Reg D Rule 501)* | `$200k` income (`$300k` joint) for 2 yrs, **OR** `$1M` net worth (ex-home), **OR** active **Series 65 / 7 / 82** license in good standing. | Pre-IPO secondary venues (Forge, EquityZen, Hiive, NPM), Reg D placements, 3(c)(1) funds, non-traded BDCs. |
| **Qualified Client** *(Rule 205-3 — **Updated June 29, 2026**, SEC IA-6961)* | **`$1.4M` AUM** or **`$2.7M` net worth** (ex-home). | Investing in or charging performance carry on 3(c)(1) funds / performance-fee SMAs. |
| **Qualified Purchaser (QP)** *(1940 Act §2(a)(51))* | **`$5M` investments** (individual/family entity) or **`$25M`** (institutional entity). | **3(c)(7)** institutional hedge/PE/VC funds & institutional co-invest tranches. |
| **Eligible Contract Participant (ECP)** *(CFTC CEA §1a(18))* | **`$10M` total assets/investments** (`$5M` if hedging / commodity pool). | OTC institutional derivatives, prime FX swaps, ISDA master agreements. |
| **Qualified Institutional Buyer (QIB)** *(Rule 144A)* | **`$100M` discretionary securities** (`$10M` for broker-dealers). | Rule 144A institutional bond, convertible, and restricted equity placements. |
| **Single-Family Office (SFO)** *(Rule 202(a)(11)(G)-1)* | Strictly family capital (`0` outside clients). | Full SEC RIA exemption while maintaining full institutional counterparty standing. |

---

## 2. All Non-Traditional & Alternative Institutional Venues

### A. Dark Pools / ATS Affiliation, DMA & Sponsored Access
- **SEC Rule 15c3-5:** Bans unfiltered ("naked") sponsored access — every DMA/ATS order must pass broker-controlled pre-trade risk/credit checks.
- **Venue Access Map:**
  - **IEX (speed-bump / D-Peg dark midpoint):** `$0` AUM minimum — accessible via IBKR Pro directed routing.
  - **Virtu POSIT / MatchIt & Bank ATSs (UBS ATS, MS Pool, Sigma X):** Accessed via agency/DMA or prime broker Smart Order Routers (SOR) and execution algos.
  - **BIDS Trading ATS:** Open-access institutional block pool via sponsoring prime/introducing broker.
  - **Liquidnet:** True peer-to-peer institutional block network requiring direct OMS/EMS blotter integration and institutional vetting.
- **Broker → Prime → Clearing Ladder:**
  - **`IBKR Pro` (`$2k`+) / `IBExecution` (`$150k`+) / `IBPrime` (emerging funds `<$50M`)**
  - **Cloud & Agency DMA Primes:** **Clear Street** (`$25k+` active / institutional Prime), **Lime Trading**, **Lightspeed**, **StoneX** (`~$250k+`), **Wedbush**, **Marex**.
  - **Joint Back Office (JBO, Reg T §220.7):** Dealer-level portfolio margin through a clearing firm, requiring **`$1,000,000` minimum equity** + Series 27 FINOP.

### B. Pre-IPO & Late-Stage Private Secondary Venues *(Accredited Only)*
| Venue | Typical Minimum | Fees & Structure |
| :--- | :--- | :--- |
| **Hiive (Clarity)** | `$25k` (`$100k+` top names) | **0% buyer fee** on direct live order-book matching (seller pays); structured funds 4.85–7.5%. |
| **EquityZen** *(Morgan Stanley)* | `$10k` (`$5k` select) | ~2.5% buyer/seller (`0%` ongoing mgmt on single-company SPVs). |
| **Forge Global** *(Schwab-integrated)* | `$100k` direct / `$5k` SPV | ~2.5% buyer (`1.5%` `>$1M`). |
| **Nasdaq Private Market (NPM)** | `$25k+` | Company-sponsored tender offers & issuer-approved direct blocks. |

*Institutional Reality:* `$250k–$1M+` tickets negotiate **direct cap-table transfers** (zero carry, subject to ROFR); smaller tickets go into SPVs (extra fees, K-1s, multi-year lockups). Never lock core liquid trading capital here until liquid capital exceeds `$500k+`.

### C. Institutional IPO, Follow-On & Block Syndicates
- Bookrunners allocate hot IPOs, discounted overnight follow-ons, and convertibles at discretion to accounts with **"stickiness"** (non-flipping) and established **relationship value** (prime balances, short-locate wallet, margin/commission footprint) — governed by **FINRA Rules 5130 & 5131** (no restricted persons, no spinning, no explicit quid pro quo).

### D. CME Exchange Seat Leasing & Direct FCM Clearing
- **CME IOM Seat Lease (Rule 106.D/106.F):** Leases for **`~$200–$400/mo`** (+ `~$2,000–$2,500` one-time clearing fee). Cuts `/ES` exchange/NFA fees from `~$1.38/side` to `~$0.40/side` (**saves `~$1.96/round-turn`**; breaks even at **~153 round-turns/mo**).
- **Direct FCMs:** EdgeClear, AMP, Ironbeam, R.J. O'Brien, StoneX, Marex, Wedbush (negotiable clearing + direct Rithmic/CQG/FIX feeds).
- **Cboe Trading Permits:** `$1,000–$5,000/mo` (only viable for high-volume institutional options desks).

### E. Immediate Institutional Yield Edge: T-Bill Margin Collateral & Alternative Yield
- **T-Bill Margin Collateral (`< 6 mo` U.S. T-Bills):** Only **1% regulatory haircut (99% collateral value)** at IBKR and T-bill-accepting FCMs. Earns state-tax-exempt Treasury yield *while simultaneously backing futures performance bonds and options margin*!
- **Surplus Wealth Diversification:** 1940-Act **Interval Funds** (`$1k–$25k`, private credit, 1099), **BDCs**, primary Treasury/muni new-issue desks, overnight repo sweeps, and **Direct Indexing** (`$50k–$100k+` automated tax-loss harvesting).

### F. Prop-Desk Backing, Multi-Manager Pods & Emerging Manager Seeding
- **Self-Funded (Best early):** 100% IP and upside control.
- **Prop / Clearing Backing** *(SMB, Trillium, Kershner, JBO partners)*: Firm buying power & low clearing for ~50%–85% trader split.
- **Multi-Manager Pods** *(Millennium, Citadel, Point72, Balyasny)*: Requires 2–3 yr verified institutional record, Sharpe `2.0–2.5+`, max drawdown `5%–10%` (high leverage, zero firm equity).
- **Emerging Manager Seeders** *(Stable, Reservoir)*: `$25M–$100M+` anchor capital + back-office for minority GP share after 1–3 yr CPA/GIPS-verified track record.

---

## 3. Institutional Credibility & Relationship Playbook

1. **Entity & LEI:** Institutional entity name (`[Name] Quantitative Partners LLC`), corporate domain/banking, and a **20-character LEI** via Bloomberg LEI / RapidLEI (`~$50–$85/yr`).
2. **Audit-Ready Live Logs (Start Day 1):** Archive monthly broker statements + automated monthly **Institutional Tearsheets & TCA** (`src/schwab_bot/analytics/tca.py`) so future CPAs (GIPS/AUP verification) and prime brokers see an unbroken live record.
3. **Series 65 Accredited Investor Shortcut (`$187` Exam):** Zero sponsor needed. **Crucial caveat:** Passing alone isn't enough — SEC Rule 501(a)(10) requires an **active IAR registration in good standing** (via State RIA or advisory affiliation). Time the exam within 1–2 years of when you'd actually activate registration.
   - **No "Sham RIA" Warning:** Do **not** form a 0-client / shell State RIA solely to manufacture Rule 501(a)(10) Accredited Investor status. State securities regulators (NASAA) and the SEC require bona fide advisory business activity ("holding out" to clients for compensation) along with ongoing Form ADV, fiduciary, books-and-records, and examination compliance; an empty shell RIA risks registration denial/revocation, regulatory sanctions, and disqualification from Rule 501(a)(10). Only activate an RIA/IAR registration when operating a genuine advisory business — otherwise rely on organic income or net-worth accreditation.
4. **1-Page Counterparty Fact Sheet & Real Networking:** Prepare entity/LEI, asset classes, expected monthly volume, collateral profile, and Rule 15c3-5 risk controls before approaching Clear Street, StoneX, Lime, or IBPrime. Network at **QuantCon**, **FIA Expo**, **BattleFin**, **STA**, and local **CFA / Quant chapters**.

---

## 4. Staged Long-Run Roadmap (Capital Rungs & ETA to Complete)

| Capital Rung | ETA to Complete *(Est.)* | Legal / Status Milestone | Venue & Execution Upgrade | Focus |
| :--- | :--- | :--- | :--- | :--- |
| **Rung 1: `< $15k` (Now)** | **3 – 12 months** *(setup/paper gate: 2–6 wks; Series 65 prep: 1–3 mos)* | Individual account; zero premature LLC/RIA overhead. Optional **Series 65** study (`$187`). | Schwab `$0` equities + limit-only execution; build immutable TCA & tearsheet logs from Trade #1. | **95% focus on safe live compounding (supported by `schwab-quant-bot`).** |
| **Rung 2: `$15k – $100k`** | **Year 1 – Year 3** *(LLC + LEI + IBKR onboarding: 2–4 wks once funded)* | Cross `$25k` PDT floor; form **Trading LLC** + **TTS / Section 475(f)**; obtain **LEI (`~$75/yr`)**. | Add **IBKR Pro** (IEX/IBKR ATS routing + CME micros) and/or **Clear Street (`$25k+`) / Lime**. Start **T-Bill collateral ladder** (1% haircut). | Scale equities/ETFs + live CME Micro Futures. |
| **Rung 3: `$100k – $500k`** | **Year 3 – Year 6** *(Portfolio Margin + Accredited / IAR setup: 1–2 mos)* | **Portfolio Margin** (`$110k–$125k+`); activate **Accredited Investor** status (income/NW or active Series 65 IAR). | Onboard `IBExecution` (`$150k+`) / StoneX (`$250k`) / Clear Street institutional desk; lease **CME IOM seat** once `>153` `/ES` RTs/mo; selective **Hiive/EquityZen** (`<=10%` surplus only). | CPA/GIPS track-record prep + direct indexing tax-loss harvesting. |
| **Rung 4: `$500k – $5M`** | **Year 6 – Year 10+** *(Prime/JBO onboarding: 1–3 mos once funded)* | Cross `$1M` Accredited NW & `$1.4M AUM / $2.7M NW` **Qualified Client** (2026); consider **JBO (`$1M+`)** or **SFO** / State RIA. | Institutional Prime Brokerage (Clear Street, StoneX, Marex, IBPrime, Wedbush) + **BIDS / POSIT / Dark ATS**, locates, repo sweeps, IPO/secondary syndicate desks. | Stay 100% self-funded or explore prop/emerging-manager backing. |
| **Rung 5: `$5M+`** | **Year 10 – Year 15+** *(faster with external seeding / prop backing)* | **Qualified Purchaser (`$5M`/`$25M`)** → **ECP (`$10M`)** → **QIB (`$100M`)**; optional 3(c)(7) fund or SFO. | Multi-prime, direct **Liquidnet/BIDS**, direct cap-table pre-IPO blocks (`$250k–$1M+`), Cboe permits, ISDA OTC, primary fixed-income desks. | Full institutional standing & generational compounding. |

> **How to read the ETAs:** Paperwork steps (LLC, LEI, IBKR, Prime onboarding, Series 65) take **weeks to a few months**. Capital-rung ETAs assume steady net compounding (~15%–30%/yr) plus ongoing cash contributions; larger monthly deposits or external prop/seed capital after a 1–3 year audited track record compress the timeline significantly.
