"""Gravion Agent — clean-room personal agent inside Gravion AI.

Chat + plan + tools + memory + screen click/type (approval gate ke
saath), Gravion Core integration aur custom API (BYOK) ke saath.
By Priyanshu Kumar Thakur.

Policy: bot khul ke jawab deta hai, normal sawalon par bina wajah
mana nahi karta. Protector hard limits rahte hain — dusro ka data,
paisa/payment, delete aur illegal harm approval/safety gate ke bina
nahi, aur aise tools yaha hain hi nahi. Ye suraksha hai, censorship
nahi.
"""
from .agent import GravionAgent

__all__ = ["GravionAgent"]
