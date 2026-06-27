from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from modules.black_scholes import black_scholes, greeks
from modules.monte_carlo import mc_european_option, mc_antithetic
from fastapi.staticfiles import StaticFiles

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class OptionParams(BaseModel):
    S: float
    K: float
    T: float
    r: float
    sigma: float
    option_type: str = 'call'
    n_paths: int = 10000

@app.post("/api/black_scholes")
def calc_bs(params: OptionParams):
    price = black_scholes(params.S, params.K, params.T, params.r, params.sigma, params.option_type)
    g = greeks(params.S, params.K, params.T, params.r, params.sigma, params.option_type)
    return {"price": price, "greeks": g}

@app.post("/api/monte_carlo")
def calc_mc(params: OptionParams):
    price, std_error = mc_european_option(params.S, params.K, params.T, params.r, params.sigma, n_paths=params.n_paths, option_type=params.option_type)
    anti_price, anti_se = mc_antithetic(params.S, params.K, params.T, params.r, params.sigma, n_paths=params.n_paths, option_type=params.option_type)
    return {
        "standard_mc": {"price": price, "std_error": std_error},
        "antithetic_mc": {"price": anti_price, "std_error": anti_se}
    }

# Mount the static frontend
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
