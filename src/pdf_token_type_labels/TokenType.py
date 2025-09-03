from enum import Enum


class TokenType(str, Enum):
	FORMULA = "Formula"
	FOOTNOTE = "Footnote"
	LIST_ITEM = "List item"
	TABLE = "Table"
	PICTURE = "Picture"
	TITLE = "Title"
	TEXT = "Text"
	PAGE_HEADER = "Page header"
	SECTION_HEADER = "Section header"
	CAPTION = "Caption"
	PAGE_FOOTER = "Page footer"

	@staticmethod
	def from_text(text: str) -> "TokenType":
		try:
			return TokenType[text.replace(" ", "_").upper()]
		except KeyError:
			return TokenType.TEXT

	@staticmethod
	def from_index(index: int) -> "TokenType":
		members = list(TokenType.__members__.values())
		try:
			return members[index]
		except IndexError:
			return TokenType.TEXT

	@staticmethod
	def from_value(value: str) -> "TokenType":
		for token_type in TokenType:
			if token_type.value == value:
				return token_type
		return TokenType.TEXT

	def get_index(self) -> int:
		members = list(TokenType.__members__.values())
		return members.index(self)
