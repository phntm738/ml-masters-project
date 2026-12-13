from passlib.context import CryptContext


class PasswordManager:
    _context = CryptContext(schemes=["bcrypt"], deprecated="auto")

    @classmethod
    def verify_password(cls, pwd: str, pwd_hash: str) -> bool:
        return cls._context.verify(pwd, pwd_hash)

    @classmethod
    def hash_password(cls, pwd: str) -> str:
        return cls._context.hash(pwd)
