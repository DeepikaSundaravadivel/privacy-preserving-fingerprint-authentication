from flask import Flask,render_template,request
import os
import model
app = Flask(__name__)
UPLOAD_FOLDER="uploads"
os.makedirs(UPLOAD_FOLDER,exist_ok=True)
@app.route("/")
def home():
    return render_template("index.html")
@app.route("/authenticate",methods=["POST"])
def authenticate():
    user_id = request.form["user_id"]
    file = request.files["file"]
    path = os.path.join(UPLOAD_FOLDER,file.filename)
    file.save(path)
    sim,result = model.authenticate_image(path,user_id)
    return render_template("result.html",
                           similarity=sim,
                           result=result)

if __name__=="__main__":
    app.run(debug=True)