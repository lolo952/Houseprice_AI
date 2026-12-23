from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ALLOWED_NEIGHBORHOODS = Literal["Ain Sebaa", "Centre", "Maarif", "Sidi Maarouf"]


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    area_m2: float | None = Field(default=None, gt=0)
    bedrooms: int | None = Field(default=None, ge=0, le=20)
    bathrooms: int | None = Field(default=None, ge=0, le=20)
    age_years: float | None = Field(default=None, ge=0, le=200)
    distance_center_km: float | None = Field(default=None, ge=0)
    neighborhood: ALLOWED_NEIGHBORHOODS | None = None
