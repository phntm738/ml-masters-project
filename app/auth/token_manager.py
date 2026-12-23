import jwt
from config import JWT_KEY
from fastapi import HTTPException


class TokenManager:
    _key = JWT_KEY
    _algorithm = "HS256"

    @classmethod
    def encode_token(cls, data: dict) -> str:
        return jwt.encode(data, cls._key, cls._algorithm)

    @classmethod
    def decode_token(cls, token: str) -> dict:
        try:
            return jwt.decode(
                jwt=token,
                key=cls._key,
                algorithms=cls._algorithm,
                options={"verify_signature": True},
            )
        except jwt.exceptions.InvalidTokenError:
            raise HTTPException(status_code=401, detail="Invalid token") from None
