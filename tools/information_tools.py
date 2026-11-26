
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
import yfinance as yf
from langchain_core.tools import tool


TIMEOUT = 12


def get_json(url, params=None):
    response = requests.get(
        url,
        params=params,
        timeout=TIMEOUT,
        headers={"User-Agent": "JarvisInformationAssistant/1.0"},
    )
    response.raise_for_status()
    return response.json()


def search_tavily(query, topic="general"):
    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        return "TAVILY_API_KEY is not configured."

    response = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "topic": topic,
            "search_depth": "basic",
            "max_results": 5,
        },
        timeout=TIMEOUT,
    )
    response.raise_for_status()

    data = response.json()
    results = data.get("results", [])

    if not results:
        return "No relevant results found."

    return "\n\n".join(
        f"Title: {item.get('title')}\n"
        f"Source: {item.get('url')}\n"
        f"Content: {item.get('content')}"
        for item in results
    )


@tool
def weather_tool(city: str) -> str:
    """Get current weather and today's forecast for a city."""
    try:
        location = get_json(
            "https://geocoding-api.open-meteo.com/v1/search",
            {"name": city, "count": 1},
        )

        places = location.get("results", [])
        if not places:
            return f"City not found: {city}"

        place = places[0]

        data = get_json(
            "https://api.open-meteo.com/v1/forecast",
            {
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": (
                    "temperature_2m,relative_humidity_2m,"
                    "apparent_temperature,weather_code,wind_speed_10m"
                ),
                "daily": (
                    "temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max"
                ),
                "forecast_days": 1,
                "timezone": "auto",
            },
        )

        current = data["current"]
        daily = data["daily"]

        return (
            f"Location: {place['name']}, {place.get('country', '')}\n"
            f"Temperature: {current['temperature_2m']} °C\n"
            f"Feels like: {current['apparent_temperature']} °C\n"
            f"Humidity: {current['relative_humidity_2m']}%\n"
            f"Wind: {current['wind_speed_10m']} km/h\n"
            f"Weather code: {current['weather_code']}\n"
            f"Today's high: {daily['temperature_2m_max'][0]} °C\n"
            f"Today's low: {daily['temperature_2m_min'][0]} °C\n"
            f"Maximum precipitation probability: "
            f"{daily['precipitation_probability_max'][0]}%\n"
            f"Observation time: {current['time']}"
        )

    except Exception as exc:
        return f"Weather lookup failed: {exc}"


@tool
def stock_tool(symbol: str) -> str:
    """Get latest available stock price using a ticker symbol."""
    try:
        ticker = yf.Ticker(symbol.upper())
        history = ticker.history(period="5d")

        if history.empty:
            return f"No stock data found for {symbol}."

        latest = history.iloc[-1]
        currency = ticker.fast_info.get("currency", "unknown")

        return (
            f"Symbol: {symbol.upper()}\n"
            f"Latest available close: {latest['Close']:.2f} "
            f"{currency}\n"
            f"Open: {latest['Open']:.2f}\n"
            f"High: {latest['High']:.2f}\n"
            f"Low: {latest['Low']:.2f}\n"
            f"Volume: {int(latest['Volume'])}\n"
            f"Trading session: {history.index[-1]}\n"
            "Note: Market data may be delayed."
        )

    except Exception as exc:
        return f"Stock lookup failed: {exc}"


@tool
def currency_tool(
    amount: float,
    from_currency: str,
    to_currency: str,
) -> str:
    """Convert money between ISO currency codes, such as USD and INR."""
    try:
        source = from_currency.upper()
        target = to_currency.upper()

        if source == target:
            return f"{amount} {source} = {amount} {target}"

        data = get_json(
            f"https://api.frankfurter.dev/v1/latest",
            {
                "base": source,
                "symbols": target,
            },
        )

        rate = data["rates"][target]
        converted = amount * rate

        return (
            f"{amount:,.2f} {source} = "
            f"{converted:,.2f} {target}\n"
            f"Exchange rate: 1 {source} = {rate} {target}\n"
            f"Rate date: {data['date']}\n"
            "Reference rate, not necessarily a live trading quote."
        )

    except Exception as exc:
        return f"Currency conversion failed: {exc}"


@tool
def time_tool(timezone: str) -> str:
    """Get current local date and time for an IANA timezone.

    Examples: Asia/Kolkata, America/New_York,
    Europe/London, Asia/Tokyo.
    """
    try:
        now = datetime.now(ZoneInfo(timezone))
        return (
            f"Timezone: {timezone}\n"
            f"Current local time: "
            f"{now.strftime('%Y-%m-%d %I:%M:%S %p %Z')}"
        )

    except Exception as exc:
        return f"Time lookup failed: {exc}"


@tool
def news_tool(topic: str) -> str:
    """Find recent news articles and headlines about a topic."""
    try:
        return search_tavily(topic, topic="news")
    except Exception as exc:
        return f"News lookup failed: {exc}"


@tool
def web_search_tool(query: str) -> str:
    """Search the web for current facts and general information."""
    try:
        return search_tavily(query)
    except Exception as exc:
        return f"Web search failed: {exc}"


@tool
def company_tool(company_name: str) -> str:
    """Find public information about a company, including
    its business, leadership, products and official website.
    """
    try:
        return search_tavily(
            f"{company_name} company official website "
            "headquarters CEO products business overview"
        )
    except Exception as exc:
        return f"Company lookup failed: {exc}"


INFORMATION_TOOLS = [
    weather_tool,
    stock_tool,
    currency_tool,
    time_tool,
    news_tool,
    web_search_tool,
    company_tool,
]
