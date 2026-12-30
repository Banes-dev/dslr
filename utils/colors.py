Reset = '\033[0m'

Valid = '✅'
Deny = '❌'

# Styles
Bold = '\033[1m'
Dim = '\033[2m'
Italic = '\033[3m'
Underline = '\033[4m'
Blink = '\033[5m'
Reverse = '\033[7m'
Strikethrough = '\033[9m'

# Couleurs de texte standard
Black = '\033[30m'
Red = '\033[31m'
Green = '\033[32m'
Yellow = '\033[33m'
Blue = '\033[34m'
Purple = '\033[35m'
Cyan = '\033[36m'
White = '\033[37m'

# Couleurs de texte vives / claires
BrightBlack = '\033[90m'   # Gris foncé
BrightRed = '\033[91m'
BrightGreen = '\033[92m'
BrightYellow = '\033[93m'
BrightBlue = '\033[94m'
BrightPurple = '\033[95m'
BrightCyan = '\033[96m'
BrightWhite = '\033[97m'

# Couleurs de fond (Background)
BgBlack = '\033[40m'
BgRed = '\033[41m'
BgGreen = '\033[42m'
BgYellow = '\033[43m'
BgBlue = '\033[44m'
BgPurple = '\033[45m'
BgCyan = '\033[46m'
BgWhite = '\033[47m'

# Couleurs de fond vives / claires
BgBrightBlack = '\033[100m'
BgBrightRed = '\033[101m'
BgBrightGreen = '\033[102m'
BgBrightYellow = '\033[103m'
BgBrightBlue = '\033[104m'
BgBrightPurple = '\033[105m'
BgBrightCyan = '\033[106m'
BgBrightWhite = '\033[107m'

# Fonctions pour RGB et 256 couleurs
def rgb(r: int, g: int, b: int) -> str:
    return f'\033[38;2;{r};{g};{b}m'

def bg_rgb(r: int, g: int, b: int) -> str:
    return f'\033[48;2;{r};{g};{b}m'

def code_256(code: int) -> str:
    return f'\033[38;5;{code}m'
