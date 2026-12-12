"""Fixed generation quality inputs. No personal manuscripts or AWS/Worker credentials."""
SPEECH = [
    "비가 그쳤어요. 이제 출발합니다.", "기차는 오후 세 시 십오 분에 도착합니다.",
    "종점까지는 열두 정거장이 남았어요.", "지민아, 천천히 걸어도 돼.",
    "서울역에서 부산역까지 가는 표 두 장 주세요.", "내일 오전 아홉 시에 다시 만나요.",
    "세 번째 서랍 안에 파란 공책이 있어.", "할머니, 식사하셨어요?",
    "고장 난 시계가 다시 움직이기 시작했다.", "바다는 짙은 푸른빛으로 물들었다.",
    "강릉에 가면 따뜻한 순두부를 먹고 싶어.", "난 괜찮아. 걱정하지 마.",
    "오늘은 12월 25일입니다.", "주문하신 상품의 가격은 32,500원입니다.",
    "오후 2시 30분, 버스가 출발했다.", "그때 민준이가 문을 두드렸어요.",
    "지금 들리는 건 무슨 소리죠?", "와, 정말 아름다운 풍경이다!",
    "설마 이걸 혼자 다 만든 거야?", "아직도 비가 오나요? 우산은 어디에 있죠?",
    "이 책은 오래전에 아버지가 남긴 것이다.", "그녀는 작은 목소리로 대답했다.",
    "우리가 그토록 찾던 길이 바로 여기였어.", "준호야! 뛰지 마, 아직 시간 있어!",
    "오늘도 수고 많으셨습니다. 편히 쉬세요.", "하나, 둘, 셋. 자, 시작합시다.",
    "다음 역은 대전, 대전역입니다.", "별빛이 희미해질 무렵 산등성이 너머로 아침 해가 떠올랐다.",
    "오늘부터 일주일 동안은 매일 같은 시간에 이곳에서 만나기로 약속했어요.",
    "작은 역의 마지막 열차가 떠나자 사람들은 저마다 가방을 들고 길 건너 버스 정류장으로 걸어갔다.",
]
SPEECH += [("가나다라마바사아자차" * 43)[:n] for n in (419, 420, 421)]
SPEECH += ["오늘도 기차를 기다립니다. " * 35, "하늘" * 421]
IMAGE = [
    ("A {} train on the left, empty track to the right, small station after rain", "yellow", "red"),
    ("A {} teapot on a wooden desk", "blue", "white"),
    ("A single {} umbrella in the rain", "red", "green"),
    ("A {} hot air balloon above a field", "purple", "yellow"),
    ("A single pear on the {} side of a white table", "left", "right"),
    ("A black cat in the {} half of the picture", "left", "right"),
    ("A red kite near the {} edge of a blue sky", "top", "bottom"),
    ("A photograph of {} on an empty table", "one apple", "two apples"),
    ("An illustration of {} in a snowy park", "one bench", "two benches"),
    ("A landscape with {} on a grassy hill", "one oak tree", "three oak trees"),
]
VIDEO = [
    "The train slowly moves to the right. Fixed camera.",
    "The train slowly moves to the left. Fixed camera.",
    "The train and camera stay completely still.",
    "The camera slowly moves closer to the train.",
    "The camera pulls back from the train.",
    "The camera slowly pans left.",
    "The camera slowly pans right.",
    "The train stays still as the camera tilts upwards.",
    "The train stays still as the camera tilts downwards.",
    "A light rain begins to fall on the stationary train.",
]
