from pydantic import BaseModel, Field


class UserData(BaseModel):
    username: str = Field(..., title="Username")
    password: str = Field(..., title="Password")


class UserRegisterData(BaseModel):
    username: str = Field(..., title="Username")
    password: str = Field(..., title="Password", min_length=8)
    password_confirm: str = Field(..., title="Password confirmation")


class PasswordChangeData(BaseModel):
    old_password: str = Field(..., title="Old password")
    new_password: str = Field(..., title="New password", min_length=8)
    new_password_confirm: str = Field(..., title="New password confirmation")
