@echo off
echo ===============================================
echo  Activating Virtual Environment...
echo ===============================================
call venv\Scripts\activate

echo.
echo ===============================================
echo  Upgrading pip and installing requirements...
echo ===============================================
python -m pip install --upgrade pip
pip install -r requirements.txt

echo.
echo ===============================================
echo  Starting Streamlit App...
echo ===============================================
streamlit run app.py

pause
